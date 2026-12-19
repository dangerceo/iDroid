// SPDX-License-Identifier: GPL-3.0-or-later

package dev.idroid.panel;

import android.bluetooth.BluetoothAdapter;
import android.bluetooth.BluetoothDevice;
import android.bluetooth.BluetoothGatt;
import android.bluetooth.BluetoothGattCallback;
import android.bluetooth.BluetoothGattCharacteristic;
import android.bluetooth.BluetoothGattDescriptor;
import android.bluetooth.BluetoothGattService;
import android.bluetooth.BluetoothProfile;
import android.content.Context;
import android.media.AudioManager;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.util.Log;
import java.util.Set;
import java.util.UUID;

/**
 * BLE GATT client for an already-bonded Samsung Gear VR Controller (SM-R324, "Oculus Threemote").
 * Uses autoConnect=true so pressing any button on the remote reconnects automatically.
 */
final class GearVrController {
    private static final String TAG = "iDroid";
    private static final UUID SERVICE_UUID = UUID.fromString("4f63756c-7573-2054-6872-65656d6f7465");
    private static final UUID DATA_UUID    = UUID.fromString("c8c51726-81bc-483b-a052-f7a14ea3d281");
    private static final UUID CMD_UUID     = UUID.fromString("c8c51726-81bc-483b-a052-f7a14ea3d282");
    private static final UUID CCCD_UUID    = UUID.fromString("00002902-0000-1000-8000-00805f9b34fb");

    private static final int BTN_TRIGGER   = 0x01;
    private static final int BTN_HOME      = 0x02;
    private static final int BTN_BACK      = 0x04;
    private static final int BTN_TOUCHPAD  = 0x08;
    private static final int BTN_VOL_UP    = 0x10;
    private static final int BTN_VOL_DOWN  = 0x20;

    private final Context context;
    private final PanelView panel;
    private final GearVrView vrView;
    private final AudioManager audio;
    private final Handler main = new Handler(Looper.getMainLooper());
    private BluetoothGatt gatt;
    private BluetoothGattCharacteristic cmdChar;
    private int prevButtons = 0;
    private boolean pinching = false;
    private float downU = 0.5f, downV = 0.5f;
    private boolean hasPadOrigin = false;
    private float padOriginX = 0f, padOriginY = 0f;
    private boolean started = false;
    private boolean firstPacketLogged = false;

    GearVrController(Context context, PanelView panel, GearVrView vrView) {
        this.context = context.getApplicationContext();
        this.panel = panel;
        this.vrView = vrView;
        this.audio = context.getSystemService(AudioManager.class);
    }

    void start() {
        if (started) return;
        started = true;
        try {
            BluetoothAdapter adapter = BluetoothAdapter.getDefaultAdapter();
            if (adapter == null || !adapter.isEnabled()) {
                Log.i(TAG, "GearVR Controller: Bluetooth disabled");
                return;
            }
            Set<BluetoothDevice> bonded = adapter.getBondedDevices();
            if (bonded != null) {
                for (BluetoothDevice d : bonded) {
                    String name = d.getName();
                    if (name != null && name.contains("Gear VR Controller")) {
                        Log.i(TAG, "GearVR Controller: connecting BLE GATT to " + name + " (" + d.getAddress() + ")");
                        gatt = d.connectGatt(context, true, callback, BluetoothDevice.TRANSPORT_LE);
                        return;
                    }
                }
            }
            String savedMac = context.getSharedPreferences("vision", Context.MODE_PRIVATE)
                    .getString("controller_mac", null);
            if (savedMac != null && BluetoothAdapter.checkBluetoothAddress(savedMac)) {
                BluetoothDevice d = adapter.getRemoteDevice(savedMac);
                Log.i(TAG, "GearVR Controller: connecting BLE GATT to saved controller_mac (" + savedMac + ")");
                gatt = d.connectGatt(context, true, callback, BluetoothDevice.TRANSPORT_LE);
                return;
            }
            Log.i(TAG, "GearVR Controller: no bonded SM-R324 remote or controller_mac found");
        } catch (Throwable t) {
            Log.w(TAG, "GearVR Controller: start failed", t);
        }
    }

    void stop() {
        started = false;
        prevButtons = 0;
        pinching = false;
        hasPadOrigin = false;
        firstPacketLogged = false;
        BluetoothGatt g = gatt;
        gatt = null;
        cmdChar = null;
        if (g != null) {
            try { g.disconnect(); } catch (Throwable ignored) {}
            try { g.close(); } catch (Throwable ignored) {}
        }
    }

    private final BluetoothGattCallback callback = new BluetoothGattCallback() {
        @Override
        public void onConnectionStateChange(BluetoothGatt g, int status, int newState) {
            if (newState == BluetoothProfile.STATE_CONNECTED) {
                Log.i(TAG, "GearVR Controller: connected (status=" + status + "), discovering services");
                try { g.discoverServices(); } catch (Throwable t) { Log.w(TAG, "GearVR Controller: discover failed", t); }
            } else if (newState == BluetoothProfile.STATE_DISCONNECTED) {
                Log.i(TAG, "GearVR Controller: disconnected (status=" + status + ")");
                prevButtons = 0;
                pinching = false;
                hasPadOrigin = false;
            }
        }

        @Override
        public void onServicesDiscovered(BluetoothGatt g, int status) {
            if (status != BluetoothGatt.GATT_SUCCESS) {
                Log.w(TAG, "GearVR Controller: service discovery failed: " + status);
                return;
            }
            try {
                BluetoothGattService svc = g.getService(SERVICE_UUID);
                if (svc == null) {
                    Log.w(TAG, "GearVR Controller: Oculus Threemote service not found");
                    return;
                }
                BluetoothGattCharacteristic dataChar = svc.getCharacteristic(DATA_UUID);
                cmdChar = svc.getCharacteristic(CMD_UUID);
                if (dataChar == null) return;
                g.setCharacteristicNotification(dataChar, true);
                BluetoothGattDescriptor cccd = dataChar.getDescriptor(CCCD_UUID);
                if (cccd != null) {
                    cccd.setValue(BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE);
                    g.writeDescriptor(cccd);
                } else {
                    enableVrMode(g);
                }
                Log.i(TAG, "GearVR Controller: notifications enabled");
            } catch (Throwable t) {
                Log.w(TAG, "GearVR Controller: setup failed", t);
            }
        }

        @Override
        public void onDescriptorWrite(BluetoothGatt g, BluetoothGattDescriptor descriptor, int status) {
            if (CCCD_UUID.equals(descriptor.getUuid())) {
                enableVrMode(g);
            }
        }

        @Override
        public void onCharacteristicChanged(BluetoothGatt g, BluetoothGattCharacteristic characteristic) {
            if (!DATA_UUID.equals(characteristic.getUuid())) return;
            byte[] data = characteristic.getValue();
            if (data == null || data.length < 59) return;
            if (!firstPacketLogged) {
                firstPacketLogged = true;
                Log.i(TAG, "GearVR Controller: first packet arrived (len=" + data.length + ")");
            }
            final int buttons = data[58] & 0xFF;
            final int axisX = ((data[54] & 0xFF) << 2) | ((data[55] & 0xC0) >>> 6);
            final int axisY = ((data[55] & 0x3F) << 4) | ((data[56] & 0xF0) >>> 4);
            final boolean padTouched = (axisX > 0 || axisY > 0);
            main.post(() -> handlePacket(buttons, axisX / 315.0f, axisY / 315.0f, padTouched));
        }
    };

    private void enableVrMode(BluetoothGatt g) {
        try {
            if (cmdChar != null) {
                cmdChar.setValue(new byte[]{0x01, 0x00});
                g.writeCharacteristic(cmdChar);
                Log.i(TAG, "GearVR Controller: VR sensor mode requested");
            }
        } catch (Throwable t) {
            Log.w(TAG, "GearVR Controller: enableVrMode failed", t);
        }
    }

    private void handlePacket(int buttons, float px, float py, boolean padTouched) {
        if (panel == null) return;
        int changed = buttons ^ prevButtons;
        int pressed = changed & buttons;
        int released = changed & ~buttons;
        prevButtons = buttons;
        long nanos = SystemClock.uptimeMillis() * 1_000_000L;

        if ((pressed & BTN_HOME) != 0) {
            Log.i(TAG, "GearVR Controller: Home -> recenter");
            if (vrView != null) vrView.recenter();
        }
        if ((pressed & BTN_BACK) != 0) {
            Log.i(TAG, "GearVR Controller: Back -> RealityLauncher");
            panel.home();
        }
        if ((pressed & BTN_VOL_UP) != 0 && audio != null) {
            audio.adjustStreamVolume(AudioManager.STREAM_MUSIC, AudioManager.ADJUST_RAISE, 0);
        }
        if ((pressed & BTN_VOL_DOWN) != 0 && audio != null) {
            audio.adjustStreamVolume(AudioManager.STREAM_MUSIC, AudioManager.ADJUST_LOWER, 0);
        }

        boolean pinchDown = ((pressed & (BTN_TRIGGER | BTN_TOUCHPAD)) != 0) && !pinching;
        boolean pinchUp = ((released & (BTN_TRIGGER | BTN_TOUCHPAD)) != 0)
                && ((buttons & (BTN_TRIGGER | BTN_TOUCHPAD)) == 0) && pinching;

        if (pinchDown) {
            pinching = true;
            float[] g = new float[2];
            if (DisplayLink.vrGaze(g)) {
                downU = g[0];
                downV = g[1];
            }
            hasPadOrigin = padTouched;
            padOriginX = px;
            padOriginY = py;
            panel.sendGazeTouch(nanos, PanelLink.DOWN, downU, downV);
        } else if (pinching && padTouched) {
            if (!hasPadOrigin) {
                hasPadOrigin = true;
                padOriginX = px;
                padOriginY = py;
            }
            float du = (px - padOriginX) * 0.65f;
            float dv = (py - padOriginY) * 0.65f;
            panel.sendGazeTouch(nanos, PanelLink.MOVE, downU + du, downV + dv);
        } else if (pinchUp) {
            pinching = false;
            float du = (hasPadOrigin && padTouched) ? (px - padOriginX) * 0.65f : 0f;
            float dv = (hasPadOrigin && padTouched) ? (py - padOriginY) * 0.65f : 0f;
            hasPadOrigin = false;
            panel.sendGazeTouch(nanos, PanelLink.UP, downU + du, downV + dv);
        }
    }
}
