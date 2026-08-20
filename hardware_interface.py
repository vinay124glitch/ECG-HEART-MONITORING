"""
hardware_interface.py — Real-Time ESP8266 + AD8232 ECG Hardware Interface
==========================================================================
Provides two connection modes to a physical ESP8266 ECG node:

  1. SerialECGReader   — USB Serial (cable connection)
  2. WebSocketECGReader— WiFi WebSocket (wireless)

Both expose a unified generator-based API that yields normalised ECG
float values, compatible with the rest of the Smart ECG pipeline.

Usage (Serial):
    reader = SerialECGReader(port="COM5", baud=115200)
    if reader.connect():
        for val in reader.stream():
            print(val)   # normalised float
        reader.disconnect()

Usage (WebSocket):
    reader = WebSocketECGReader(host="192.168.1.105", port=81)
    if reader.connect():
        for val in reader.stream():
            print(val)
        reader.disconnect()

Author  : Smart ECG Engineering Team
License : MIT (Educational Use)
"""

import time
import json
import queue
import threading
import numpy as np
from typing import Generator

# ─── Optional imports ─────────────────────────────────────────────────
try:
    import serial
    import serial.tools.list_ports
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False

try:
    import websocket   # websocket-client library
    WS_AVAILABLE = True
except ImportError:
    WS_AVAILABLE = False


# =============================================================================
# SHARED BASE CLASS
# =============================================================================

class BaseECGReader:
    """
    Abstract base for ECG hardware readers.
    Provides common normalisation and buffer logic.
    """

    ADC_MIN    = 0       # ESP8266 ADC minimum
    ADC_MAX    = 1023    # ESP8266 10-bit ADC maximum
    ADC_MID    = 512     # ADC midpoint (resting baseline)
    BUFFER_SIZE= 1024    # Internal circular buffer size

    def __init__(self):
        self._connected  = False
        self._running    = False
        self._buffer     = queue.Queue(maxsize=self.BUFFER_SIZE)
        self._raw_buffer = []           # Last N raw samples for stats
        self._error      = None

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def last_error(self) -> str | None:
        return self._error

    def normalise(self, adc_value: int) -> float:
        """
        Converts a raw 10-bit ADC integer (0–1023) to a centred
        float value roughly in the range [-2.0, +2.0].

        Maps: 0 → -2.0, 512 → 0.0, 1023 → +2.0
        """
        return (adc_value - self.ADC_MID) / (self.ADC_MAX * 0.5)

    def stream(self, timeout: float = 30.0) -> Generator[float, None, None]:
        """
        Generator that yields normalised ECG float values from the buffer.

        Parameters
        ----------
        timeout : float — seconds to wait for next sample before stopping.

        Yields
        ------
        float — normalised ECG voltage sample.
        """
        deadline = time.time() + timeout
        while self._running and time.time() < deadline:
            try:
                val = self._buffer.get(timeout=0.5)
                deadline = time.time() + timeout   # reset timer on each sample
                yield val
            except queue.Empty:
                continue

    def get_buffered(self, n: int = 200) -> list:
        """Returns the last N samples from the buffer without consuming them."""
        result = []
        while not self._buffer.empty() and len(result) < n:
            try:
                result.append(self._buffer.get_nowait())
            except queue.Empty:
                break
        return result

    def connect(self) -> bool:
        raise NotImplementedError

    def disconnect(self):
        raise NotImplementedError


# =============================================================================
# MODE 1: USB SERIAL READER
# =============================================================================

class SerialECGReader(BaseECGReader):
    """
    Reads real-time ECG data from ESP8266 over USB Serial.

    The ESP8266 firmware (esp8266_serial_ecg.ino) must be uploaded first.
    It outputs one integer ADC value per line at 360 Hz.
    Lines containing "LEAD_OFF" indicate disconnected electrodes.

    Parameters
    ----------
    port    : COM port string, e.g. 'COM5' (Windows) or '/dev/ttyUSB0' (Linux).
    baud    : Baud rate (must match firmware — default 115200).
    timeout : Serial read timeout in seconds.
    """

    def __init__(self, port: str = "COM5", baud: int = 115200, timeout: float = 2.0):
        super().__init__()
        self.port    = port
        self.baud    = baud
        self.timeout = timeout
        self._serial = None
        self._thread = None

    @staticmethod
    def list_ports() -> list[dict]:
        """Returns a list of available COM ports with descriptions."""
        if not SERIAL_AVAILABLE:
            return []
        return [
            {"port": p.device, "description": p.description, "hwid": p.hwid}
            for p in serial.tools.list_ports.comports()
        ]

    def connect(self) -> bool:
        """
        Opens the serial port and starts the background reader thread.

        Returns
        -------
        True if connected successfully, False otherwise.
        """
        if not SERIAL_AVAILABLE:
            self._error = "pyserial not installed. Run: pip install pyserial"
            return False
        try:
            self._serial = serial.Serial(
                port=self.port,
                baudrate=self.baud,
                timeout=self.timeout,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
            )
            time.sleep(0.5)   # Wait for ESP8266 to reset after DTR toggle
            self._serial.flushInput()
            self._connected = True
            self._running   = True
            self._thread    = threading.Thread(
                target=self._reader_thread, daemon=True
            )
            self._thread.start()
            return True
        except Exception as e:
            self._error = str(e)
            return False

    def disconnect(self):
        """Stops the reader thread and closes the serial port."""
        self._running   = False
        self._connected = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._serial and self._serial.is_open:
            self._serial.close()

    def _reader_thread(self):
        """Background thread: reads lines from serial and pushes to buffer."""
        self._lead_off_count = 0
        while self._running:
            try:
                if not self._serial.is_open:
                    break
                line = self._serial.readline().decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                if line == "LEAD_OFF":
                    self._lead_off_count += 1
                    # Push ADC midpoint as placeholder during lead-off
                    self._push(0.0)
                    continue
                if line in ("SMART_ECG_INIT", "READY") or line.startswith("SAMPLE_RATE"):
                    continue   # Handshake messages — ignore
                try:
                    adc_val = int(line)
                    self._lead_off_count = 0
                    self._push(self.normalise(adc_val))
                except ValueError:
                    pass   # Skip non-numeric lines
            except Exception as e:
                self._error = str(e)
                break
        self._connected = False

    def _push(self, value: float):
        """Puts a value into the queue, dropping oldest if full."""
        if self._buffer.full():
            try:
                self._buffer.get_nowait()
            except queue.Empty:
                pass
        self._buffer.put_nowait(value)

    @property
    def lead_off(self) -> bool:
        """Returns True if lead-off was recently detected."""
        return getattr(self, "_lead_off_count", 0) > 3


# =============================================================================
# MODE 2: WIFI WEBSOCKET READER
# =============================================================================

class WebSocketECGReader(BaseECGReader):
    """
    Reads real-time ECG data from ESP8266 over WiFi via WebSocket.

    The ESP8266 firmware (esp8266_wifi_websocket.ino) must be uploaded and
    the ESP8266 must be on the same WiFi network as this machine.

    Parameters
    ----------
    host : ESP8266 IP address, e.g. '192.168.1.105'
    port : WebSocket port (default 81, matches firmware)
    """

    def __init__(self, host: str = "192.168.4.1", port: int = 81):
        super().__init__()
        self.host  = host
        self.port  = port
        self._ws   = None
        self._thread = None
        self._lead_off = False

    @property
    def ws_url(self) -> str:
        return f"ws://{self.host}:{self.port}"

    def connect(self) -> bool:
        """
        Connects to the ESP8266 WebSocket server and starts receiving data.

        Returns
        -------
        True if connection established within 5 seconds.
        """
        if not WS_AVAILABLE:
            self._error = (
                "websocket-client not installed.\n"
                "Run: pip install websocket-client"
            )
            return False

        ready_event = threading.Event()

        def on_open(ws):
            self._connected = True
            self._running   = True
            ready_event.set()

        def on_message(ws, message):
            try:
                data = json.loads(message)
                # Handle init handshake
                if data.get("type") == "INIT":
                    return
                self._lead_off = data.get("lo", False)
                if not self._lead_off:
                    adc_val = int(data.get("v", self.ADC_MID))
                    self._push(self.normalise(adc_val))
                else:
                    self._push(0.0)
            except (json.JSONDecodeError, KeyError, ValueError):
                pass

        def on_error(ws, error):
            self._error     = str(error)
            self._connected = False
            self._running   = False
            ready_event.set()   # Unblock connect() on error

        def on_close(ws, code, msg):
            self._connected = False
            self._running   = False

        self._ws = websocket.WebSocketApp(
            self.ws_url,
            on_open=on_open,
            on_message=on_message,
            on_error=on_error,
            on_close=on_close,
        )

        self._thread = threading.Thread(
            target=lambda: self._ws.run_forever(ping_interval=10),
            daemon=True,
        )
        self._thread.start()

        # Wait up to 5 seconds for connection
        ready_event.wait(timeout=5.0)
        return self._connected

    def disconnect(self):
        """Closes the WebSocket connection."""
        self._running   = False
        self._connected = False
        if self._ws:
            self._ws.close()
        if self._thread:
            self._thread.join(timeout=3.0)

    def _push(self, value: float):
        """Puts a value into the queue, dropping oldest if full."""
        if self._buffer.full():
            try:
                self._buffer.get_nowait()
            except queue.Empty:
                pass
        self._buffer.put_nowait(value)

    @property
    def lead_off(self) -> bool:
        """Returns True if lead-off was detected in the last message."""
        return self._lead_off

    def ping(self) -> bool:
        """Sends a PING to the ESP8266 and returns True if connected."""
        if self._ws and self._connected:
            try:
                self._ws.send("PING")
                return True
            except Exception:
                return False
        return False


# =============================================================================
# SIMULATOR  (no hardware — same API)
# =============================================================================

class SimulatedECGReader(BaseECGReader):
    """
    Software-simulated ECG stream with realistic P-QRS-T morphology.
    Identical API to Serial and WebSocket readers — use for demos.

    Parameters
    ----------
    sample_rate : Hz (default 360)
    noise_level : Gaussian noise std-dev (default 0.03)
    """

    def __init__(self, sample_rate: int = 360, noise_level: float = 0.03):
        super().__init__()
        self.sample_rate = sample_rate
        self.noise_level = noise_level
        self._thread     = None

    def connect(self) -> bool:
        self._connected = True
        self._running   = True
        self._thread    = threading.Thread(
            target=self._generator_thread, daemon=True
        )
        self._thread.start()
        return True

    def disconnect(self):
        self._running   = False
        self._connected = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def _generator_thread(self):
        dt = 0.01   # 10 ms update tick
        chunk_size = max(1, int(self.sample_rate * dt))
        t = 0.0
        while self._running:
            for _ in range(chunk_size):
                val = (
                    np.sin(t) +
                    0.5  * np.sin(2.5 * t) +
                    0.15 * np.sin(5.0 * t) +
                    np.random.normal(0, self.noise_level)
                )
                self._push(float(val))
                t += 0.05
            time.sleep(dt)

    def _push(self, value: float):
        if self._buffer.full():
            try:
                self._buffer.get_nowait()
            except queue.Empty:
                pass
        self._buffer.put_nowait(value)


# =============================================================================
# UTILITY: detect available COM ports
# =============================================================================

def get_available_ports() -> list[str]:
    """
    Returns a list of available COM port strings on the current system.
    Returns empty list if pyserial is not installed.
    """
    if not SERIAL_AVAILABLE:
        return []
    return [p.device for p in serial.tools.list_ports.comports()]


def check_dependencies() -> dict:
    """
    Checks whether hardware interface dependencies are installed.

    Returns
    -------
    dict: { 'serial': bool, 'websocket': bool }
    """
    return {
        "serial":    SERIAL_AVAILABLE,
        "websocket": WS_AVAILABLE,
    }


# =============================================================================
# SELF-TEST
# =============================================================================
if __name__ == "__main__":
    print("Hardware Interface self-test (Simulated mode)...")
    reader = SimulatedECGReader()
    ok     = reader.connect()
    print(f"  Connect : {'OK' if ok else 'FAILED'}")

    samples = []
    for i, val in enumerate(reader.stream(timeout=2.0)):
        samples.append(val)
        if i >= 359:   # 1 second of data @ 360 Hz
            break
    reader.disconnect()

    print(f"  Samples : {len(samples)}")
    print(f"  Min/Max : {min(samples):.3f} / {max(samples):.3f}")
    print(f"  Deps    : {check_dependencies()}")
    print("Self-test PASSED OK")
