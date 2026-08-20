/*
================================================================================
  ESP8266 + AD8232 ECG Firmware — MODE 1: USB Serial Stream
  Smart ECG Analysis Platform v2.0
================================================================================
  Hardware Connections:
  ┌──────────────┬──────────────────────────────────────────────┐
  │  AD8232 Pin  │  ESP8266 NodeMCU Pin                         │
  ├──────────────┼──────────────────────────────────────────────┤
  │  OUTPUT      │  A0  (Analog Input — only ADC on ESP8266)    │
  │  LO+         │  D1  (GPIO5 — Lead-Off Detection +)          │
  │  LO-         │  D2  (GPIO4 — Lead-Off Detection -)          │
  │  3.3V        │  3V3                                         │
  │  GND         │  GND                                         │
  └──────────────┴──────────────────────────────────────────────┘

  Electrode Placement:
  • RA (Right Arm)  — Right side below collarbone
  • LA (Left Arm)   — Left  side below collarbone
  • RL (Right Leg)  — Lower right abdomen / right hip

  Serial Output Format (one value per line):
    LEAD_OFF          → leads disconnected
    <integer_value>   → ADC reading (0–1023)

  Baud Rate : 115200
  Sample Rate: ~360 Hz (matches MIT-BIH standard)

  Arduino IDE Setup:
  1. Install ESP8266 board: https://arduino.esp8266.com/stable/package_esp8266com_index.json
  2. Board: "NodeMCU 1.0 (ESP-12E Module)"
  3. Upload Speed: 115200
  4. Flash Size: 4MB (FS: 2MB OTA: ~1019KB)

  Author  : Smart ECG Engineering Team
  License : MIT (Educational Use)
================================================================================
*/

// ─── Pin Definitions ──────────────────────────────────────────────────
#define ECG_PIN   A0    // AD8232 analog output → ESP8266 A0
#define LO_PLUS   D1    // Lead-off detection positive (GPIO5)
#define LO_MINUS  D2    // Lead-off detection negative (GPIO4)

// ─── Sampling Configuration ───────────────────────────────────────────
#define SAMPLE_RATE_HZ  360           // Target: 360 Hz (MIT-BIH standard)
#define SAMPLE_INTERVAL_US  2778      // 1,000,000 / 360 ≈ 2778 µs

// ─── Global State ─────────────────────────────────────────────────────
unsigned long lastSampleTime = 0;
unsigned long sampleCount    = 0;

void setup() {
  // Initialize serial communication
  Serial.begin(115200);
  while (!Serial) { delay(10); }  // Wait for serial port

  // Configure lead-off detection pins as inputs
  pinMode(LO_PLUS,  INPUT);
  pinMode(LO_MINUS, INPUT);

  Serial.println("SMART_ECG_INIT");           // Handshake marker
  Serial.print("SAMPLE_RATE:");
  Serial.println(SAMPLE_RATE_HZ);
  Serial.println("READY");
  delay(200);
}

void loop() {
  unsigned long now = micros();

  // Enforce precise sample timing
  if (now - lastSampleTime >= SAMPLE_INTERVAL_US) {
    lastSampleTime = now;

    // Check lead-off detection — if either pin is HIGH, leads are disconnected
    if (digitalRead(LO_PLUS) == HIGH || digitalRead(LO_MINUS) == HIGH) {
      Serial.println("LEAD_OFF");
    } else {
      // Read ADC (0–1023 on ESP8266, 10-bit)
      int ecgValue = analogRead(ECG_PIN);
      Serial.println(ecgValue);
      sampleCount++;
    }
  }
}
