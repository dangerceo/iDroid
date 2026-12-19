// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "gearvr_stereo.h"
#include <jni.h>
#include <pthread.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <GLES2/gl2ext.h>
#include <android/log.h>
#include <dlfcn.h>
#include <errno.h>
#include <math.h>
#include <poll.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "iDroid", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "iDroid", __VA_ARGS__)

static JavaVM* g_jvm = NULL;
static jobject g_cam_st = NULL;
static jmethodID g_cam_update_mid = NULL;
static jmethodID g_cam_mat_mid = NULL;
static unsigned int g_cam_tex = 0;
static pthread_mutex_t g_cam_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_cam_ready = 0;
static int g_cam_enabled = 1;
static int g_cam_dirty = 0;
static int g_cam_has_frame = 0;
static uint64_t g_cam_frames = 0;
static int g_cam_mat_logged = 0;
static int g_cam_display_rot = 90;

enum { kCacheSlots = 16 };

typedef struct {
  uint64_t id;
  AHardwareBuffer* ahb;
  EGLImageKHR image;
  GLuint tex;
  uint32_t width;
  uint32_t height;
  uint64_t last_used;
} TexSlot;

typedef struct {
  uint64_t id;
  AHardwareBuffer* buffer;
  uint32_t width;
  uint32_t height;
  int fence;
  uint32_t generation;
  uint32_t seq;
  int forward_fence;
} PendingFrame;

static pthread_mutex_t g_vr_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_vr_cond = PTHREAD_COND_INITIALIZER;

static GearVrReleaseFn g_release_cb = NULL;
static ANativeWindow* g_vr_window = NULL;
static int g_vr_window_changed = 0;
static int g_vr_thread_started = 0;
static int g_forget_requested = 0;

static PendingFrame g_pending = {.fence = -1};
static int g_has_pending = 0;

static float g_qx = 0.0f, g_qy = 0.0f, g_qz = 0.0f, g_qw = 1.0f;
static float g_ref_qx = 0.0f, g_ref_qy = 0.0f, g_ref_qz = 0.0f, g_ref_qw = 1.0f;
static int g_has_ref = 0;
static float g_landscape_sign = 1.0f;
static float g_gaze_u = 0.5f, g_gaze_v = 0.5f;
static int g_gaze_hit = 0;

static PFNEGLGETNATIVECLIENTBUFFERANDROIDPROC p_eglGetNativeClientBufferANDROID = NULL;
static PFNEGLCREATEIMAGEKHRPROC p_eglCreateImageKHR = NULL;
static PFNEGLDESTROYIMAGEKHRPROC p_eglDestroyImageKHR = NULL;
static PFNGLEGLIMAGETARGETTEXTURE2DOESPROC p_glEGLImageTargetTexture2DOES = NULL;

static int64_t now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static void release_pending_cam_locked(PendingFrame* f) {
  if (f->buffer) {
    AHardwareBuffer_release(f->buffer);
    f->buffer = NULL;
  }
  if (g_release_cb && f->generation != 0) {
    g_release_cb(f->generation, f->seq, f->fence, f->forward_fence);
    f->fence = -1;
    f->generation = 0;
  } else if (f->fence >= 0) {
    close(f->fence);
    f->fence = -1;
  }
}

static void build_head_rot(float qx, float qy, float qz, float qw,
                           float rqx, float rqy, float rqz, float rqw,
                           float s, float m[9]) {
  float dx =  rqw * qx - rqx * qw - rqy * qz + rqz * qy;
  float dy =  rqw * qy + rqx * qz - rqy * qw - rqz * qx;
  float dz =  rqw * qz - rqx * qy + rqy * qx - rqz * qw;
  float dw =  rqw * qw + rqx * qx + rqy * qy + rqz * qz;
  float len = sqrtf(dx * dx + dy * dy + dz * dz + dw * dw);
  if (len > 1e-6f) { dx /= len; dy /= len; dz /= len; dw /= len; }
  else { dx = dy = dz = 0.0f; dw = 1.0f; }
  float rx = -s * dy;
  float ry =  s * dx;
  float rz =      dz;
  float rw =      dw;
  float xx = rx * rx, yy = ry * ry, zz = rz * rz;
  float xy = rx * ry, xz = rx * rz, yz = ry * rz;
  float wx = rw * rx, wy = rw * ry, wz = rw * rz;
  m[0] = 1.0f - 2.0f * (yy + zz); m[1] = 2.0f * (xy + wz);        m[2] = 2.0f * (xz - wy);
  m[3] = 2.0f * (xy - wz);        m[4] = 1.0f - 2.0f * (xx + zz); m[5] = 2.0f * (yz + wx);
  m[6] = 2.0f * (xz + wy);        m[7] = 2.0f * (yz - wx);        m[8] = 1.0f - 2.0f * (xx + yy);
}

static void update_gaze_from_rot(const float m[9]) {
  float dx = -m[6], dy = -m[7], dz = -m[8];
  if (dz >= -0.05f) {
    g_gaze_hit = 0;
    return;
  }
  float t = -1.85f / dz;
  float hx = t * dx;
  float hy = t * dy;
  float u = (hx / 2.40f) + 0.5f;
  float v = 0.5f - (hy / 1.35f);
  if (u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f) {
    g_gaze_u = u;
    g_gaze_v = v;
    g_gaze_hit = 1;
  } else {
    g_gaze_hit = 0;
  }
}

static const char* kVertSrc =
    "#version 300 es\n"
    "layout(location = 0) in vec2 aPos;\n"
    "out vec2 vUv;\n"
    "void main() {\n"
    "  vUv = aPos * 0.5 + 0.5;\n"
    "  gl_Position = vec4(aPos, 0.0, 1.0);\n"
    "}\n";

static const char* kFragSrc =
    "#version 300 es\n"
    "#extension GL_OES_EGL_image_external_essl3 : require\n"
    "precision highp float;\n"
    "in vec2 vUv;\n"
    "out vec4 fragColor;\n"
    "uniform sampler2D uTex;\n"
    "uniform int uHasTex;\n"
    "uniform samplerExternalOES uCamTex;\n"
    "uniform int uHasCam;\n"
    "uniform mat4 uCamTexMat;\n"
    "uniform int uCamFlip180;\n"
    "uniform int uCamRotDeg;\n"
    "uniform float uEyeSign;\n" // -1.0 left, +1.0 right
    "uniform mat3 uHeadRot;\n"
    "uniform vec2 uGaze;\n"
    "uniform int uGazeHit;\n"
    "\n"
    "// S10+ & Gear VR SM-R325 factory calibration (CatmullRom10)\n"
    "float catmullRom10(float rNorm) {\n"
    "  const float k[11] = float[11](\n"
    "    1.0000, 1.0280, 1.0614, 1.1022, 1.1532, 1.2154,\n"
    "    1.2939, 1.4002, 1.5476, 1.7573, 2.0250\n"
    "  );\n"
    "  float t = clamp(rNorm, 0.0, 1.0) * 10.0;\n"
    "  int i = int(floor(t));\n"
    "  if (i >= 10) return k[10];\n"
    "  float f = t - float(i);\n"
    "  float p0 = k[max(i - 1, 0)];\n"
    "  float p1 = k[i];\n"
    "  float p2 = k[min(i + 1, 10)];\n"
    "  float p3 = k[min(i + 2, 10)];\n"
    "  float f2 = f * f;\n"
    "  float f3 = f2 * f;\n"
    "  return 0.5 * ((2.0 * p1) + (-p0 + p2) * f +\n"
    "         (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * f2 +\n"
    "         (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * f3);\n"
    "}\n"
    "\n"
    "vec3 sampleSpatial(vec2 tanXy, vec3 eyePos) {\n"
    "  vec3 ray = normalize(uHeadRot * vec3(tanXy, -1.0));\n"
    "  float g = clamp(ray.y * 0.5 + 0.5, 0.0, 1.0);\n"
    "  vec3 bg = mix(vec3(0.015, 0.018, 0.028), vec3(0.03, 0.04, 0.07), g);\n"
    "  if (uHasCam != 0) {\n"
    "    // Head-locked 16:9 passthrough centered on the optical axis.\n"
    "    // SurfaceTexture.getTransformMatrix() maps portrait UVs into sensor buffer UVs.\n"
    "    vec2 rawUv = vec2(0.5 + tanXy.x / 1.92, 0.5 + tanXy.y / 1.08);\n"
    "    vec2 edgeD = abs(rawUv - 0.5) * 2.0;\n"
    "    float camMask = (1.0 - smoothstep(0.92, 1.0, edgeD.x)) *\n"
    "                    (1.0 - smoothstep(0.92, 1.0, edgeD.y));\n"
    "    if (camMask > 0.001) {\n"
    "      vec2 cl = clamp(rawUv, 0.0, 1.0);\n"
    "      vec2 pUv = (uCamRotDeg == 270) ? vec2(1.0 - cl.y, cl.x) : vec2(cl.y, 1.0 - cl.x);\n"
    "      vec2 camUv = (uCamTexMat * vec4(pUv, 0.0, 1.0)).xy;\n"
    "      vec3 camCol = texture(uCamTex, camUv).rgb;\n"
    "      bg = mix(bg, camCol, camMask);\n"
    "    }\n"
    "  }\n"
    "  if (ray.z >= -0.02) {\n"
    "    return bg;\n"
    "  }\n"
    "  float t = (-1.85 - eyePos.z) / ray.z;\n"
    "  vec3 hit = eyePos + t * ray;\n"
    "  float u = (hit.x / 2.40) + 0.5;\n"
    "  float v = 0.5 - (hit.y / 1.35);\n"
    "  vec3 col = bg;\n"
    "  if (u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0) {\n"
    "    if (uHasTex != 0) {\n"
    "      vec3 panelCol = texture(uTex, vec2(u, v)).rgb;\n"
    "      float luma = max(panelCol.r, max(panelCol.g, panelCol.b));\n"
    "      float panelAlpha = (uHasCam != 0) ? smoothstep(0.008, 0.040, luma) : 1.0;\n"
    "      col = mix(bg, panelCol, panelAlpha);\n"
    "    }\n"
    "    if (uGazeHit != 0) {\n"
    "      float d = length(vec2((u - uGaze.x) * 1.7778, v - uGaze.y));\n"
    "      float halo = smoothstep(0.014, 0.009, d) * (1.0 - smoothstep(0.006, 0.003, d));\n"
    "      float ring = smoothstep(0.0105, 0.0085, d) * (1.0 - smoothstep(0.0062, 0.0042, d));\n"
    "      float dotMask = smoothstep(0.0036, 0.0018, d);\n"
    "      col = mix(col, vec3(0.0), halo * 0.45);\n"
    "      col = mix(col, vec3(1.0), max(ring * 0.85, dotMask * 0.90));\n"
    "    }\n"
    "  }\n"
    "  return col;\n"
    "}\n"
    "\n"
    "void main() {\n"
    "  // S10+ half-panel: 73.89 x 70.00 mm; IPD 62.0 mm -> lens center offset\n"
    "  // Cradle offset -0.86 mm vertically\n"
    "  float halfW = 36.945;\n"
    "  float halfH = 35.00;\n"
    "  float lensOffsetX = 31.0 - 36.945; // -5.945 mm from eye center\n"
    "  vec2 mm = vec2((vUv.x - 0.5) * 2.0 * halfW - uEyeSign * lensOffsetX,\n"
    "                 (vUv.y - 0.5) * 2.0 * halfH + 0.86);\n"
    "  float maxR = 39.80 * tan(radians(45.5)); // 91 deg FOV\n"
    "  float r = length(mm);\n"
    "  float rNorm = r / maxR;\n"
    "  float vig = smoothstep(1.06, 0.94, rNorm);\n"
    "  if (vig <= 0.001) {\n"
    "    fragColor = vec4(0.0, 0.0, 0.0, 1.0);\n"
    "    return;\n"
    "  }\n"
    "  vec2 dir = r > 1e-5 ? (mm / r) : vec2(0.0);\n"
    "  float warp = catmullRom10(rNorm);\n"
    "  // RGB Chromatic Aberration pre-compensation\n"
    "  float rR = rNorm * (1.0 - 0.006 * rNorm - 0.010 * rNorm * rNorm) * warp;\n"
    "  float rG = rNorm * warp;\n"
    "  float rB = rNorm * (1.0 + 0.009 * rNorm + 0.010 * rNorm * rNorm) * warp;\n"
    "  float fovScale = tan(radians(45.5));\n"
    "  vec3 eyePos = vec3(uEyeSign * 0.031, 0.0, 0.0);\n"
    "  float cr = sampleSpatial(dir * rR * fovScale, eyePos).r;\n"
    "  float cg = sampleSpatial(dir * rG * fovScale, eyePos).g;\n"
    "  float cb = sampleSpatial(dir * rB * fovScale, eyePos).b;\n"
    "  fragColor = vec4(vec3(cr, cg, cb) * vig, 1.0);\n"
    "}\n";

static GLuint compile_shader(GLenum type, const char* src) {
  GLuint s = glCreateShader(type);
  glShaderSource(s, 1, &src, NULL);
  glCompileShader(s);
  GLint ok = 0;
  glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
  if (!ok) {
    char log[512];
    glGetShaderInfoLog(s, sizeof log, NULL, log);
    LOGE("GearVR shader compile failed: %s", log);
    glDeleteShader(s);
    return 0;
  }
  return s;
}

static GLuint build_program(void) {
  GLuint vs = compile_shader(GL_VERTEX_SHADER, kVertSrc);
  GLuint fs = compile_shader(GL_FRAGMENT_SHADER, kFragSrc);
  if (!vs || !fs) {
    if (vs) glDeleteShader(vs);
    if (fs) glDeleteShader(fs);
    return 0;
  }
  GLuint p = glCreateProgram();
  glAttachShader(p, vs);
  glAttachShader(p, fs);
  glLinkProgram(p);
  glDeleteShader(vs);
  glDeleteShader(fs);
  GLint ok = 0;
  glGetProgramiv(p, GL_LINK_STATUS, &ok);
  if (!ok) {
    char log[512];
    glGetProgramInfoLog(p, sizeof log, NULL, log);
    LOGE("GearVR program link failed: %s", log);
    glDeleteProgram(p);
    return 0;
  }
  return p;
}


static void clear_cache(EGLDisplay dpy, TexSlot slots[kCacheSlots]) {
  for (int i = 0; i < kCacheSlots; ++i) {
    if (slots[i].tex) glDeleteTextures(1, &slots[i].tex);
    if (slots[i].image != EGL_NO_IMAGE_KHR && p_eglDestroyImageKHR)
      p_eglDestroyImageKHR(dpy, slots[i].image);
    if (slots[i].ahb) AHardwareBuffer_release(slots[i].ahb);
    memset(&slots[i], 0, sizeof slots[i]);
    slots[i].image = EGL_NO_IMAGE_KHR;
  }
}

static GLuint bind_ahb_texture(EGLDisplay dpy, TexSlot slots[kCacheSlots], uint64_t id,
                               AHardwareBuffer* ahb, uint32_t w, uint32_t h, uint64_t frame_tick) {
  for (int i = 0; i < kCacheSlots; ++i) {
    if (slots[i].tex && slots[i].id == id && slots[i].ahb == ahb) {
      slots[i].last_used = frame_tick;
      return slots[i].tex;
    }
  }
  int slot = -1;
  uint64_t oldest = UINT64_MAX;
  for (int i = 0; i < kCacheSlots; ++i) {
    if (!slots[i].tex) { slot = i; break; }
    if (slots[i].last_used < oldest) { oldest = slots[i].last_used; slot = i; }
  }
  if (slots[slot].tex) glDeleteTextures(1, &slots[slot].tex);
  if (slots[slot].image != EGL_NO_IMAGE_KHR && p_eglDestroyImageKHR)
    p_eglDestroyImageKHR(dpy, slots[slot].image);
  if (slots[slot].ahb) AHardwareBuffer_release(slots[slot].ahb);
  memset(&slots[slot], 0, sizeof slots[slot]);
  slots[slot].image = EGL_NO_IMAGE_KHR;

  if (!p_eglGetNativeClientBufferANDROID || !p_eglCreateImageKHR || !p_glEGLImageTargetTexture2DOES)
    return 0;

  EGLClientBuffer cbuf = p_eglGetNativeClientBufferANDROID(ahb);
  if (!cbuf) return 0;
  const EGLint attrs[] = {EGL_IMAGE_PRESERVED_KHR, EGL_TRUE, EGL_NONE};
  EGLImageKHR img = p_eglCreateImageKHR(dpy, EGL_NO_CONTEXT, EGL_NATIVE_BUFFER_ANDROID, cbuf, attrs);
  if (img == EGL_NO_IMAGE_KHR) {
    LOGE("GearVR: eglCreateImageKHR failed: 0x%x", eglGetError());
    return 0;
  }

  GLuint tex = 0;
  glActiveTexture(GL_TEXTURE0);
  glGenTextures(1, &tex);
  glBindTexture(GL_TEXTURE_2D, tex);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  p_glEGLImageTargetTexture2DOES(GL_TEXTURE_2D, img);
  GLenum terr = glGetError();
  if (terr != GL_NO_ERROR) {
    LOGE("GearVR: glEGLImageTargetTexture2DOES(EXTERNAL_OES) err=0x%x", (unsigned)terr);
  }

  AHardwareBuffer_acquire(ahb);
  slots[slot].id = id;
  slots[slot].ahb = ahb;
  slots[slot].image = img;
  slots[slot].tex = tex;
  slots[slot].width = w;
  slots[slot].height = h;
  slots[slot].last_used = frame_tick;
  return tex;
}

static void* vr_thread_main(void* arg) {
  (void)arg;
  setpriority(PRIO_PROCESS, 0, -8);

  p_eglGetNativeClientBufferANDROID =
      (PFNEGLGETNATIVECLIENTBUFFERANDROIDPROC)eglGetProcAddress("eglGetNativeClientBufferANDROID");
  p_eglCreateImageKHR = (PFNEGLCREATEIMAGEKHRPROC)eglGetProcAddress("eglCreateImageKHR");
  p_eglDestroyImageKHR = (PFNEGLDESTROYIMAGEKHRPROC)eglGetProcAddress("eglDestroyImageKHR");
  p_glEGLImageTargetTexture2DOES =
      (PFNGLEGLIMAGETARGETTEXTURE2DOESPROC)eglGetProcAddress("glEGLImageTargetTexture2DOES");

  EGLDisplay dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
  eglInitialize(dpy, NULL, NULL);

  const EGLint cfg_attrs[] = {
      EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
      EGL_SURFACE_TYPE, EGL_WINDOW_BIT,
      EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
      EGL_NONE};
  EGLConfig cfg = NULL;
  EGLint ncfg = 0;
  eglChooseConfig(dpy, cfg_attrs, &cfg, 1, &ncfg);

  const EGLint ctx_attrs[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
  EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx_attrs);
  EGLSurface surf = EGL_NO_SURFACE;
  ANativeWindow* cur_win = NULL;

  GLuint prog = 0;
  GLuint vao = 0, vbo = 0;
  GLint uTex = -1, uHasTex = -1, uCamTex = -1, uHasCam = -1, uCamTexMat = -1, uCamFlip180 = -1, uCamRotDeg = -1;
  AHardwareBuffer_Desc last_desc; memset(&last_desc, 0, sizeof last_desc);
  GLint uEyeSign = -1, uHeadRot = -1, uGaze = -1, uGazeHit = -1;
  TexSlot slots[kCacheSlots];
  for (int i = 0; i < kCacheSlots; ++i) {
    memset(&slots[i], 0, sizeof slots[i]);
    slots[i].image = EGL_NO_IMAGE_KHR;
  }

  GLuint cur_tex = 0;
  uint32_t cur_ahb_w = 0, cur_ahb_h = 0;
  uint64_t ahb_frames = 0;
  uint64_t tick = 0;
  int64_t fps_t0 = now_ns();
  uint64_t fps_frames = 0;
  double warp_ms_sum = 0.0;
  int jvm_attached = 0;
  PendingFrame held_pf = {.fence = -1};
  int has_held = 0;
  float cam_mat[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};

  for (;;) {
    ANativeWindow* want_win = NULL;
    int win_changed = 0;
    int forget = 0;
    PendingFrame pf = {.fence = -1};
    int got_frame = 0;
    float qx, qy, qz, qw, rqx, rqy, rqz, rqw, lsign;

    pthread_mutex_lock(&g_vr_lock);
    while (!g_vr_window) {
      if (cur_win) break;
      pthread_cond_wait(&g_vr_cond, &g_vr_lock);
    }
    want_win = g_vr_window;
    win_changed = g_vr_window_changed;
    g_vr_window_changed = 0;
    forget = g_forget_requested;
    g_forget_requested = 0;
    if (g_has_pending) {
      pf = g_pending;
      memset(&g_pending, 0, sizeof g_pending);
      g_pending.fence = -1;
      g_has_pending = 0;
      got_frame = 1;
    }
    qx = g_qx; qy = g_qy; qz = g_qz; qw = g_qw;
    rqx = g_ref_qx; rqy = g_ref_qy; rqz = g_ref_qz; rqw = g_ref_qw;
    lsign = g_landscape_sign;
    pthread_mutex_unlock(&g_vr_lock);

    if (win_changed || want_win != cur_win) {
      if (has_held) {
        release_pending_cam_locked(&held_pf);
        has_held = 0;
      }
      if (surf != EGL_NO_SURFACE) {
        clear_cache(dpy, slots);
        cur_tex = 0;
        cur_ahb_w = cur_ahb_h = 0;
        eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        eglDestroySurface(dpy, surf);
        surf = EGL_NO_SURFACE;
      }
      if (cur_win) {
        ANativeWindow_release(cur_win);
        cur_win = NULL;
      }
      if (want_win) {
        ANativeWindow_acquire(want_win);
        cur_win = want_win;
        surf = eglCreateWindowSurface(dpy, cfg, cur_win, NULL);
        if (surf != EGL_NO_SURFACE && eglMakeCurrent(dpy, surf, surf, ctx)) {
          eglSwapInterval(dpy, 1);
          if (!prog) {
            prog = build_program();
            if (prog) {
              uTex = glGetUniformLocation(prog, "uTex");
              uHasTex = glGetUniformLocation(prog, "uHasTex");
              uCamTex = glGetUniformLocation(prog, "uCamTex");
              uHasCam = glGetUniformLocation(prog, "uHasCam");
              uCamTexMat = glGetUniformLocation(prog, "uCamTexMat");
              uCamFlip180 = glGetUniformLocation(prog, "uCamFlip180");
              uCamRotDeg = glGetUniformLocation(prog, "uCamRotDeg");
              uEyeSign = glGetUniformLocation(prog, "uEyeSign");
              uHeadRot = glGetUniformLocation(prog, "uHeadRot");
              uGaze = glGetUniformLocation(prog, "uGaze");
              uGazeHit = glGetUniformLocation(prog, "uGazeHit");
              if (!g_cam_tex) {
                glGenTextures(1, &g_cam_tex);
                glBindTexture(GL_TEXTURE_EXTERNAL_OES, g_cam_tex);
                glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
              }
              static const float quad[] = {-1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f};
              glGenVertexArrays(1, &vao);
              glGenBuffers(1, &vbo);
              glBindVertexArray(vao);
              glBindBuffer(GL_ARRAY_BUFFER, vbo);
              glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
              glEnableVertexAttribArray(0);
              glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
            }
          }
          LOGI("GearVR ATW: surface ready (%dx%d, prog=%u, camTex=%u)",
               ANativeWindow_getWidth(cur_win), ANativeWindow_getHeight(cur_win), prog, g_cam_tex);
        }
      }
    }

    if (forget && surf != EGL_NO_SURFACE) {
      if (has_held) {
        release_pending_cam_locked(&held_pf);
        has_held = 0;
      }
      clear_cache(dpy, slots);
      cur_tex = 0;
      cur_ahb_w = cur_ahb_h = 0;
    }

    if (got_frame) {
      if (pf.fence >= 0) {
        struct pollfd pfd = {.fd = pf.fence, .events = POLLIN};
        poll(&pfd, 1, 50);
      }
      if (surf != EGL_NO_SURFACE && pf.buffer) {
        GLuint t = bind_ahb_texture(dpy, slots, pf.id, pf.buffer, pf.width, pf.height, ++tick);
        if (t) {
          cur_tex = t;
          cur_ahb_w = pf.width;
          cur_ahb_h = pf.height;
          ++ahb_frames;
          AHardwareBuffer_describe(pf.buffer, &last_desc);
          if (ahb_frames == 1) {
            LOGI("GearVR ATW: first guest AHardwareBuffer frame received (%ux%u, tex=%u, fmt=%u, stride=%u, usage=0x%llx)",
                 pf.width, pf.height, cur_tex, last_desc.format, last_desc.stride,
                 (unsigned long long)last_desc.usage);
          }
        }
      }
      // Keep the newly bound buffer alive until after eglSwapBuffers completes;
      // release the previously held buffer now.
      if (has_held) {
        release_pending_cam_locked(&held_pf);
        has_held = 0;
      }
      held_pf = pf;
      has_held = 1;
    }

    if (surf == EGL_NO_SURFACE || !cur_win || !prog) {
      usleep(16000);
      continue;
    }

    int64_t t0 = now_ns();
    int w = ANativeWindow_getWidth(cur_win);
    int h = ANativeWindow_getHeight(cur_win);
    if (w <= 0 || h <= 0) {
      usleep(16000);
      continue;
    }
    float rot[9];
    build_head_rot(qx, qy, qz, qw, rqx, rqy, rqz, rqw, lsign, rot);
    update_gaze_from_rot(rot);

    glUseProgram(prog);
    glBindVertexArray(vao);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, cur_tex);
    glUniform1i(uTex, 0);

    int has_cam = 0;
    uint64_t cam_frames_snap = 0;
    pthread_mutex_lock(&g_cam_lock);
    jobject st = g_cam_st;
    jmethodID mid = g_cam_update_mid;
    jmethodID mat_mid = g_cam_mat_mid;
    int cam_ready = g_cam_ready && g_cam_enabled;
    int cam_dirty = g_cam_dirty;
    g_cam_dirty = 0;
    int cam_has_frame = g_cam_has_frame;
    cam_frames_snap = g_cam_frames;
    int display_rot = g_cam_display_rot;
    pthread_mutex_unlock(&g_cam_lock);

    if (st && mid && cam_ready && g_jvm && g_cam_tex && (cam_dirty || cam_has_frame)) {
      JNIEnv* jenv = NULL;
      jint env_rc = (*g_jvm)->GetEnv(g_jvm, (void**)&jenv, JNI_VERSION_1_6);
      if (env_rc == JNI_EDETACHED) {
        if ((*g_jvm)->AttachCurrentThread(g_jvm, &jenv, NULL) == JNI_OK && jenv) {
          jvm_attached = 1;
          env_rc = JNI_OK;
        }
      }
      if (env_rc == JNI_OK && jenv) {
        if (cam_dirty) {
          (*jenv)->CallVoidMethod(jenv, st, mid);
          if ((*jenv)->ExceptionCheck(jenv)) {
            (*jenv)->ExceptionDescribe(jenv);
            (*jenv)->ExceptionClear(jenv);
          } else if (mat_mid) {
            jfloatArray arr = (*jenv)->NewFloatArray(jenv, 16);
            if (arr) {
              (*jenv)->CallVoidMethod(jenv, st, mat_mid, arr);
              if (!(*jenv)->ExceptionCheck(jenv)) {
                (*jenv)->GetFloatArrayRegion(jenv, arr, 0, 16, cam_mat);
                if (!g_cam_mat_logged) {
                  g_cam_mat_logged = 1;
                  LOGI("GearVR Passthrough: first camMat [%.2f %.2f %.2f %.2f | %.2f %.2f %.2f %.2f | rot=%d]",
                       cam_mat[0], cam_mat[1], cam_mat[4], cam_mat[5],
                       cam_mat[12], cam_mat[13], cam_mat[10], cam_mat[15], display_rot);
                }
              } else {
                (*jenv)->ExceptionClear(jenv);
              }
              (*jenv)->DeleteLocalRef(jenv, arr);
            }
          }
        }
        if (uCamTexMat >= 0) glUniformMatrix4fv(uCamTexMat, 1, GL_FALSE, cam_mat);
        if (uCamFlip180 >= 0) glUniform1i(uCamFlip180, display_rot == 270 ? 1 : 0);
        if (uCamRotDeg >= 0) glUniform1i(uCamRotDeg, display_rot);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_EXTERNAL_OES, g_cam_tex);
        glUniform1i(uCamTex, 1);
        has_cam = cam_has_frame ? 1 : 0;
      }
    }
    glUniform1i(uHasCam, has_cam);
    glActiveTexture(GL_TEXTURE0);
    glUniform1i(uHasTex, cur_tex ? 1 : 0);
    glUniformMatrix3fv(uHeadRot, 1, GL_FALSE, rot);
    glUniform2f(uGaze, g_gaze_u, g_gaze_v);
    glUniform1i(uGazeHit, g_gaze_hit);

    glViewport(0, 0, w / 2, h);
    glUniform1f(uEyeSign, -1.0f);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

    glViewport(w / 2, 0, w - w / 2, h);
    glUniform1f(uEyeSign, 1.0f);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

    int64_t t1 = now_ns();
    warp_ms_sum += (double)(t1 - t0) / 1e6;

    eglSwapBuffers(dpy, surf);
    ++fps_frames;
    int64_t now = now_ns();
    if (now - fps_t0 >= 2000000000LL) {
      double dt = (double)(now - fps_t0) / 1e9;
      GLenum err = glGetError();
      LOGI("GearVR ATW: %.1f fps, warp %.2f ms, ahb=%u (%ux%u, fmt=%u, u=0x%llx, n=%llu), cam=%d (n=%llu), gaze=(%.2f,%.2f,hit=%d), glErr=0x%x",
           fps_frames / dt, warp_ms_sum / fps_frames, cur_tex, cur_ahb_w, cur_ahb_h,
           last_desc.format, (unsigned long long)last_desc.usage, (unsigned long long)ahb_frames,
           has_cam, (unsigned long long)cam_frames_snap,
           g_gaze_u, g_gaze_v, g_gaze_hit, (unsigned)err);
      fps_t0 = now;
      fps_frames = 0;
      warp_ms_sum = 0.0;
    }
  }
  if (has_held) release_pending_cam_locked(&held_pf);
  if (jvm_attached && g_jvm) (*g_jvm)->DetachCurrentThread(g_jvm);
  return NULL;
}

void gearvr_stereo_set_release_cb(GearVrReleaseFn cb) {
  pthread_mutex_lock(&g_vr_lock);
  g_release_cb = cb;
  pthread_mutex_unlock(&g_vr_lock);
}

void gearvr_stereo_set_window(ANativeWindow* window) {
  pthread_mutex_lock(&g_vr_lock);
  if (g_vr_window) ANativeWindow_release(g_vr_window);
  g_vr_window = window;
  if (g_vr_window) ANativeWindow_acquire(g_vr_window);
  g_vr_window_changed = 1;
  if (!g_vr_thread_started && window) {
    g_vr_thread_started = 1;
    pthread_t t;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    pthread_create(&t, &attr, vr_thread_main, NULL);
    pthread_attr_destroy(&attr);
  }
  pthread_cond_signal(&g_vr_cond);
  pthread_mutex_unlock(&g_vr_lock);
}

int gearvr_stereo_is_active(void) {
  pthread_mutex_lock(&g_vr_lock);
  int active = g_vr_window != NULL;
  pthread_mutex_unlock(&g_vr_lock);
  return active;
}

void gearvr_stereo_on_frame(uint64_t id, AHardwareBuffer* buffer, uint32_t width, uint32_t height,
                            int fence, uint32_t generation, uint32_t seq, int forward_fence) {
  pthread_mutex_lock(&g_vr_lock);
  if (g_has_pending) {
    release_pending_cam_locked(&g_pending);
    g_has_pending = 0;
  }
  if (buffer) AHardwareBuffer_acquire(buffer);
  g_pending = (PendingFrame){
      .id = id,
      .buffer = buffer,
      .width = width,
      .height = height,
      .fence = fence,
      .generation = generation,
      .seq = seq,
      .forward_fence = forward_fence,
  };
  g_has_pending = 1;
  pthread_cond_signal(&g_vr_cond);
  pthread_mutex_unlock(&g_vr_lock);
}

void gearvr_stereo_forget_buffers(void) {
  pthread_mutex_lock(&g_vr_lock);
  if (g_has_pending) {
    release_pending_cam_locked(&g_pending);
    g_has_pending = 0;
  }
  g_forget_requested = 1;
  pthread_cond_signal(&g_vr_cond);
  pthread_mutex_unlock(&g_vr_lock);
}

void gearvr_stereo_set_pose(float qx, float qy, float qz, float qw, float mode_or_recenter) {
  float len = sqrtf(qx * qx + qy * qy + qz * qz + qw * qw);
  if (len > 1e-6f) { qx /= len; qy /= len; qz /= len; qw /= len; }
  else { qx = qy = qz = 0.0f; qw = 1.0f; }
  pthread_mutex_lock(&g_vr_lock);
  if (!g_has_ref || mode_or_recenter == 0.0f) {
    g_ref_qx = qx; g_ref_qy = qy; g_ref_qz = qz; g_ref_qw = qw;
    g_has_ref = 1;
  }
  if (mode_or_recenter != 0.0f) {
    g_landscape_sign = mode_or_recenter < 0.0f ? -1.0f : 1.0f;
  }
  g_qx = qx; g_qy = qy; g_qz = qz; g_qw = qw;
  pthread_mutex_unlock(&g_vr_lock);
}

void gearvr_stereo_get_gaze(float* out_u, float* out_v, int* out_hit) {
  pthread_mutex_lock(&g_vr_lock);
  if (out_u) *out_u = g_gaze_u;
  if (out_v) *out_v = g_gaze_v;
  if (out_hit) *out_hit = g_gaze_hit;
  pthread_mutex_unlock(&g_vr_lock);
}

JNIEXPORT jint JNICALL Java_dev_idroid_panel_GearVrView_nativeGetCamTexId(JNIEnv* env, jclass cls) {
  (void)env; (void)cls;
  return (jint)g_cam_tex;
}

JNIEXPORT void JNICALL Java_dev_idroid_panel_GearVrView_nativeSetCameraSurfaceTexture(
    JNIEnv* env, jclass cls, jobject st) {
  (void)cls;
  if (!g_jvm) (*env)->GetJavaVM(env, &g_jvm);
  pthread_mutex_lock(&g_cam_lock);
  if (g_cam_st) {
    (*env)->DeleteGlobalRef(env, g_cam_st);
    g_cam_st = NULL;
  }
  g_cam_ready = 0;
  g_cam_dirty = 0;
  g_cam_has_frame = 0;
  g_cam_mat_logged = 0;
  if (st) {
    g_cam_st = (*env)->NewGlobalRef(env, st);
    jclass st_cls = (*env)->GetObjectClass(env, st);
    g_cam_update_mid = (*env)->GetMethodID(env, st_cls, "updateTexImage", "()V");
    g_cam_mat_mid = (*env)->GetMethodID(env, st_cls, "getTransformMatrix", "([F)V");
    g_cam_ready = 1;
  }
  pthread_mutex_unlock(&g_cam_lock);
}

JNIEXPORT void JNICALL Java_dev_idroid_panel_GearVrView_nativeMarkCamFrame(
    JNIEnv* env, jclass cls, jint displayRotDeg) {
  (void)env; (void)cls;
  pthread_mutex_lock(&g_cam_lock);
  g_cam_dirty = 1;
  g_cam_has_frame = 1;
  ++g_cam_frames;
  g_cam_display_rot = (int)displayRotDeg;
  pthread_mutex_unlock(&g_cam_lock);
}

JNIEXPORT void JNICALL Java_dev_idroid_panel_GearVrView_nativeSetPassthroughEnabled(
    JNIEnv* env, jclass cls, jboolean enabled) {
  (void)env; (void)cls;
  pthread_mutex_lock(&g_cam_lock);
  g_cam_enabled = enabled ? 1 : 0;
  pthread_mutex_unlock(&g_cam_lock);
}
