// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef IDROID_GEARVR_STEREO_H
#define IDROID_GEARVR_STEREO_H

#include <android/hardware_buffer.h>
#include <android/native_window.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*GearVrReleaseFn)(uint32_t generation, uint32_t seq, int fence, int forward_fence);

void gearvr_stereo_set_release_cb(GearVrReleaseFn cb);
void gearvr_stereo_set_window(ANativeWindow* window);
int gearvr_stereo_is_active(void);

// Takes ownership of `fence` (>= 0) and will release `(generation, seq)` via release_cb.
void gearvr_stereo_on_frame(uint64_t id, AHardwareBuffer* buffer, uint32_t width, uint32_t height,
                            int fence, uint32_t generation, uint32_t seq, int forward_fence);

void gearvr_stereo_forget_buffers(void);
void gearvr_stereo_set_pose(float qx, float qy, float qz, float qw, float yaw_offset_rad);
void gearvr_stereo_get_gaze(float* out_u, float* out_v, int* out_hit);

#ifdef __cplusplus
}
#endif

#endif
