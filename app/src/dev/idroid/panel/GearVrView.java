// SPDX-License-Identifier: GPL-3.0-or-later

package dev.idroid.panel;

import android.Manifest;
import android.content.Context;
import android.content.pm.PackageManager;
import android.graphics.SurfaceTexture;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.SystemClock;
import android.util.Log;
import android.util.Range;
import android.view.Display;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.view.Surface;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import java.util.Arrays;
import java.util.Collections;

/**
 * Full-screen Gear VR SM-R325 stereo overlay for Device.VISION when stereo_sbs is enabled.
 * Renders zero-copy AHardwareBuffer frames via DisplayLink/gearvr_stereo.c with 3DoF head-tracking,
 * direct low-latency Camera2 AR passthrough, gaze-raycasted touchpad input, and SM-R324 BLE remote.
 */
final class GearVrView extends SurfaceView implements SurfaceHolder.Callback, SensorEventListener {
    private static final String TAG = "iDroid";

    private static native int nativeGetCamTexId();
    private static native void nativeSetCameraSurfaceTexture(SurfaceTexture st);
    private static native void nativeMarkCamFrame(int displayRotDeg);
    private static native void nativeSetPassthroughEnabled(boolean enabled);

    private final PanelView panel;
    private final SensorManager sensors;
    private final Sensor rotSensor;
    private final GearVrController controller;

    private boolean needRecenter = true;
    private boolean surfaceAlive = false;
    private boolean passthroughEnabled = true;

    private final float[] gazeUv = new float[2];
    private float prevGazeU = 0.5f, prevGazeV = 0.5f;
    private boolean hasPrevGaze = false;
    private float touchStartX, touchStartY, downGazeU = 0.5f, downGazeV = 0.5f;
    private long downUptimeMs = 0L;
    private boolean touchActive = false;
    private long lastHoverMs = 0L;

    private HandlerThread camThread;
    private Handler camHandler;
    private CameraDevice camDevice;
    private CameraCaptureSession camSession;
    private SurfaceTexture camSt;
    private Surface camSurface;
    private boolean firstCamFrameLogged = false;

    GearVrView(Context context, PanelView panel) {
        super(context);
        this.panel = panel;
        this.sensors = context.getSystemService(SensorManager.class);
        this.rotSensor = sensors != null ? sensors.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR) : null;
        this.passthroughEnabled = context.getSharedPreferences("vision", Context.MODE_PRIVATE)
                .getBoolean("passthrough", true);
        this.controller = new GearVrController(context, panel, this);
        getHolder().addCallback(this);
        setZOrderMediaOverlay(true);
        setFocusable(true);
        setFocusableInTouchMode(true);
        nativeSetPassthroughEnabled(passthroughEnabled);
    }

    void onResume() {
        passthroughEnabled = getContext().getSharedPreferences("vision", Context.MODE_PRIVATE)
                .getBoolean("passthrough", true);
        nativeSetPassthroughEnabled(passthroughEnabled);
        if (sensors != null && rotSensor != null) {
            sensors.registerListener(this, rotSensor, SensorManager.SENSOR_DELAY_FASTEST);
        }
        if (surfaceAlive && camDevice == null && passthroughEnabled) {
            startPassthroughCamera();
        }
        needRecenter = true;
        controller.start();
        requestFocus();
    }

    void onPause() {
        controller.stop();
        if (sensors != null) {
            sensors.unregisterListener(this);
        }
    }

    private int currentDisplayRotDeg() {
        Display d = getDisplay();
        if (d == null) return 90;
        switch (d.getRotation()) {
            case Surface.ROTATION_0: return 0;
            case Surface.ROTATION_90: return 90;
            case Surface.ROTATION_180: return 180;
            case Surface.ROTATION_270: return 270;
            default: return 90;
        }
    }

    private void startPassthroughCamera() {
        if (!passthroughEnabled || !surfaceAlive) return;
        if (getContext().checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            Log.w(TAG, "GearVR Passthrough: CAMERA permission not granted");
            return;
        }
        int texId = nativeGetCamTexId();
        if (texId == 0) {
            postDelayed(this::startPassthroughCamera, 50);
            return;
        }
        if (camDevice != null) return;
        try {
            if (camThread == null) {
                camThread = new HandlerThread("GearVrCam");
                camThread.start();
                camHandler = new Handler(camThread.getLooper());
            }
            CameraManager cm = (CameraManager) getContext().getSystemService(Context.CAMERA_SERVICE);
            if (cm == null) return;
            String backId = null;
            int sensorOrient = 90;
            for (String id : cm.getCameraIdList()) {
                CameraCharacteristics cc = cm.getCameraCharacteristics(id);
                Integer facing = cc.get(CameraCharacteristics.LENS_FACING);
                if (facing != null && facing == CameraCharacteristics.LENS_FACING_BACK) {
                    backId = id;
                    Integer so = cc.get(CameraCharacteristics.SENSOR_ORIENTATION);
                    if (so != null) sensorOrient = so;
                    break;
                }
            }
            if (backId == null) return;
            final int soLog = sensorOrient;
            firstCamFrameLogged = false;
            camSt = new SurfaceTexture(texId);
            camSt.setDefaultBufferSize(1280, 720);
            camSt.setOnFrameAvailableListener(st -> {
                int rotDeg = currentDisplayRotDeg();
                if (!firstCamFrameLogged) {
                    firstCamFrameLogged = true;
                    Log.i(TAG, "GearVR Passthrough: first camera frame arrived (sensorOrient="
                            + soLog + ", displayRot=" + rotDeg + ")");
                }
                nativeMarkCamFrame(rotDeg);
            }, camHandler);
            camSurface = new Surface(camSt);
            nativeSetCameraSurfaceTexture(camSt);
            final String chosenId = backId;
            cm.openCamera(chosenId, new CameraDevice.StateCallback() {
                @Override public void onOpened(CameraDevice camera) {
                    camDevice = camera;
                    try {
                        CameraCharacteristics cc = cm.getCameraCharacteristics(chosenId);
                        CaptureRequest.Builder b = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
                        b.addTarget(camSurface);
                        b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO);
                        b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE,
                                CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF);
                        Range<Integer>[] ranges = cc.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES);
                        Range<Integer> best = null;
                        if (ranges != null) {
                            for (Range<Integer> r : ranges) {
                                if (r.getUpper() == 60 && r.getLower() == 60) { best = r; break; }
                                if (best == null || r.getUpper() > best.getUpper()
                                        || (r.getUpper().equals(best.getUpper()) && r.getLower() > best.getLower())) {
                                    best = r;
                                }
                            }
                        }
                        if (best != null) b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, best);
                        Log.i(TAG, "GearVR Passthrough: camera " + chosenId + " opened, sensorOrient="
                                + soLog + ", ranges=" + Arrays.toString(ranges) + ", chosen=" + best);
                        camera.createCaptureSession(Collections.singletonList(camSurface),
                            new CameraCaptureSession.StateCallback() {
                                @Override public void onConfigured(CameraCaptureSession session) {
                                    Log.i(TAG, "GearVR Passthrough: session configured");
                                    camSession = session;
                                    try { session.setRepeatingRequest(b.build(), null, camHandler); }
                                    catch (Exception e) { Log.e(TAG, "GearVR Passthrough: setRepeatingRequest failed", e); }
                                }
                                @Override public void onConfigureFailed(CameraCaptureSession session) {
                                    Log.e(TAG, "GearVR Passthrough: session configure failed");
                                }
                            }, camHandler);
                    } catch (Exception e) {
                        Log.e(TAG, "GearVR Passthrough: session setup failed", e);
                    }
                }
                @Override public void onDisconnected(CameraDevice camera) {
                    Log.w(TAG, "GearVR Passthrough: camera disconnected");
                    try { camera.close(); } catch (Exception ignored) {}
                    camDevice = null;
                }
                @Override public void onError(CameraDevice camera, int error) {
                    Log.e(TAG, "GearVR Passthrough: camera error " + error);
                    try { camera.close(); } catch (Exception ignored) {}
                    camDevice = null;
                }
            }, camHandler);
        } catch (Exception e) {
            Log.e(TAG, "GearVR Passthrough: openCamera failed", e);
        }
    }

    private void stopPassthroughCamera() {
        nativeSetCameraSurfaceTexture(null);
        if (camSession != null) { try { camSession.close(); } catch (Exception ignored) {} camSession = null; }
        if (camDevice != null) { try { camDevice.close(); } catch (Exception ignored) {} camDevice = null; }
        if (camSurface != null) { camSurface.release(); camSurface = null; }
        if (camSt != null) { camSt.release(); camSt = null; }
        if (camThread != null) { camThread.quitSafely(); camThread = null; camHandler = null; }
    }

    void recenter() {
        needRecenter = true;
    }

    @Override
    public void surfaceCreated(SurfaceHolder holder) {
        surfaceAlive = true;
        DisplayLink.vrSurface(holder.getSurface());
        if (passthroughEnabled) startPassthroughCamera();
    }

    @Override
    public void surfaceChanged(SurfaceHolder holder, int format, int width, int height) {
        surfaceAlive = true;
        if (width > height) needRecenter = true;
        DisplayLink.vrSurface(holder.getSurface());
    }

    @Override
    public void surfaceDestroyed(SurfaceHolder holder) {
        surfaceAlive = false;
        stopPassthroughCamera();
        DisplayLink.vrSurface(null);
    }

    @Override
    public void onSensorChanged(SensorEvent event) {
        if (event.sensor.getType() != Sensor.TYPE_GAME_ROTATION_VECTOR) return;
        float[] q = new float[4];
        SensorManager.getQuaternionFromVector(q, event.values); // [w, x, y, z]
        int rotDeg = currentDisplayRotDeg();
        float sign = (rotDeg == 270) ? -1.0f : 1.0f;
        if (needRecenter) {
            DisplayLink.vrPose(q[1], q[2], q[3], q[0], 0.0f);
            DisplayLink.vrPose(q[1], q[2], q[3], q[0], sign);
            needRecenter = false;
            Log.i(TAG, "GearVR ATW: pose recentered (displayRot=" + rotDeg + ")");
        } else {
            DisplayLink.vrPose(q[1], q[2], q[3], q[0], sign);
        }
        if (DisplayLink.vrGaze(gazeUv) && !touchActive && panel != null) {
            long nowMs = SystemClock.uptimeMillis();
            if (nowMs - lastHoverMs >= 25L && (!hasPrevGaze
                    || Math.abs(gazeUv[0] - prevGazeU) > 0.0015f
                    || Math.abs(gazeUv[1] - prevGazeV) > 0.0015f)) {
                lastHoverMs = nowMs;
                prevGazeU = gazeUv[0];
                prevGazeV = gazeUv[1];
                hasPrevGaze = true;
                panel.sendVisionHover(nowMs * 1_000_000L, prevGazeU, prevGazeV);
            }
        }
    }

    @Override
    public void onAccuracyChanged(Sensor sensor, int accuracy) { }

    @Override
    public boolean onKeyDown(int keyCode, KeyEvent event) {
        if (panel != null && (keyCode == KeyEvent.KEYCODE_ENTER
                || keyCode == KeyEvent.KEYCODE_DPAD_CENTER
                || keyCode == KeyEvent.KEYCODE_BUTTON_A)) {
            if (event.getRepeatCount() == 0) {
                float[] g = new float[2];
                if (DisplayLink.vrGaze(g)) {
                    downGazeU = g[0];
                    downGazeV = g[1];
                }
                panel.sendGazeTouch(event.getEventTime() * 1_000_000L, PanelLink.DOWN, downGazeU, downGazeV);
            }
            return true;
        }
        return super.onKeyDown(keyCode, event);
    }

    @Override
    public boolean onKeyUp(int keyCode, KeyEvent event) {
        if (panel != null && (keyCode == KeyEvent.KEYCODE_ENTER
                || keyCode == KeyEvent.KEYCODE_DPAD_CENTER
                || keyCode == KeyEvent.KEYCODE_BUTTON_A)) {
            panel.sendGazeTouch(event.getEventTime() * 1_000_000L, PanelLink.UP, downGazeU, downGazeV);
            return true;
        }
        return super.onKeyUp(keyCode, event);
    }

    @Override
    public boolean onTouchEvent(MotionEvent event) {
        if (panel == null) return false;
        int action = event.getActionMasked();
        long nanos = event.getEventTime() * 1_000_000L;
        if (action == MotionEvent.ACTION_POINTER_DOWN && event.getPointerCount() == 2) {
            recenter();
            return true;
        }
        if (action == MotionEvent.ACTION_DOWN) {
            touchActive = true;
            downUptimeMs = SystemClock.uptimeMillis();
            touchStartX = event.getX();
            touchStartY = event.getY();
            if (DisplayLink.vrGaze(gazeUv)) {
                downGazeU = gazeUv[0];
                downGazeV = gazeUv[1];
            } else {
                downGazeU = prevGazeU;
                downGazeV = prevGazeV;
            }
            panel.sendGazeTouch(nanos, PanelLink.DOWN, downGazeU, downGazeV);
        } else if (action == MotionEvent.ACTION_MOVE) {
            float du = (event.getX() - touchStartX) / Math.max(1f, getWidth());
            float dv = (event.getY() - touchStartY) / Math.max(1f, getHeight());
            panel.sendGazeTouch(nanos, PanelLink.MOVE, downGazeU + du, downGazeV + dv);
        } else if (action == MotionEvent.ACTION_UP || action == MotionEvent.ACTION_CANCEL) {
            touchActive = false;
            final float du = (event.getX() - touchStartX) / Math.max(1f, getWidth());
            final float dv = (event.getY() - touchStartY) / Math.max(1f, getHeight());
            final int phase = action == MotionEvent.ACTION_CANCEL ? PanelLink.CANCEL : PanelLink.UP;
            final float targetU = downGazeU + du;
            final float targetV = downGazeV + dv;
            long elapsed = SystemClock.uptimeMillis() - downUptimeMs;
            if (phase == PanelLink.UP && elapsed < 60L) {
                postDelayed(() -> panel.sendGazeTouch(SystemClock.uptimeMillis() * 1_000_000L, phase, targetU, targetV), 60L - elapsed);
            } else {
                panel.sendGazeTouch(nanos, phase, targetU, targetV);
            }
        }
        return true;
    }
}
