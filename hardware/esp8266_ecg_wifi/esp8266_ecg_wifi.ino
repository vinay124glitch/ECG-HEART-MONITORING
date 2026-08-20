/*
================================================================================
  ESP8266 + AD8232 Live ECG Wi-Fi Firmware
  Smart ECG Analysis Platform v2.0
================================================================================
  Hardware Circuit Wiring:
  ------------------------
  AD8232 ECG Sensor    --->  ESP8266 (NodeMCU v1.0 / ESP-12E)
    3.3V               --->  3V3
    GND                --->  GND
    OUTPUT             --->  A0  (10-bit ADC, range 0 to 1023)
    LO+ (Lead Off +)   --->  D5  (NodeMCU GPIO14 / D5)
    LO- (Lead Off -)   --->  D6  (NodeMCU GPIO12 / D6)

  ADC Scaling Notice:
  -------------------
  ESP8266 NodeMCU onboard ADC (A0) operates from 0.0V to 3.3V (or 0–1.0V bare
chip). 10-bit resolution gives discrete integer values from 0 (0V) to 1023
(3.3V). Resting baseline voltage from AD8232 output (~1.65V) reads around ADC
value ~512.

  Required Arduino IDE Libraries:
  -------------------------------
  Install via Sketch -> Include Library -> Manage Libraries:
  1. "WebSockets" by Markus Sattler (v2.3.0 or higher)
  2. "ArduinoJson" by Benoit Blanchon (v6.0 or higher)

  Arduino IDE Board Settings:
  ---------------------------
  Board    : NodeMCU 1.0 (ESP-12E Module)
  CPU Freq : 160 MHz (Recommended for smooth Wi-Fi + WebSocket handling)
  Flash    : 4MB (FS: 1MB / OTA: ~1012KB)
  Baud Rate: 115200 for Serial Monitor

  Author  : Smart ECG Engineering Team
  License : MIT (Educational & Student Project Use)
================================================================================
*/

#include <ArduinoJson.h>
#include <ESP8266WebServer.h>
#include <ESP8266WiFi.h>
#include <WebSocketsServer.h>

// =============================================================================
// STEP 4 CONFIGURATION — REPLACE WITH YOUR WI-FI CREDENTIALS
// =============================================================================
const char *WIFI_SSID = "Vinay";        // Replace with your Wi-Fi SSID
const char *WIFI_PASSWORD = "12345678"; // Replace with your Wi-Fi Password

// =============================================================================
// HARDWARE PIN & SAMPLING CONFIGURATION
// =============================================================================
#define ECG_PIN A0      // AD8232 Analog Output pin
#define LO_PLUS_PIN D5  // Lead-Off Detection LO+ (NodeMCU GPIO14 / D5)
#define LO_MINUS_PIN D6 // Lead-Off Detection LO- (NodeMCU GPIO12 / D6)
#define LED_PIN D4      // Built-in LED (Active LOW on NodeMCU)

#define SAMPLE_RATE_HZ                                                         \
  360 // Sampling rate in Hz (matches MIT-BIH 360 Hz standard)
#define SAMPLE_INTERVAL_US                                                     \
  (1000000UL / SAMPLE_RATE_HZ) // Microseconds per sample (~2777 us)
#define ENABLE_LEAD_OFF true // Set to false if LO+ / LO- pins are disconnected

// =============================================================================
// SERVERS & GLOBALS
// =============================================================================
ESP8266WebServer httpServer(80);
WebSocketsServer wsServer(81);

unsigned long lastSampleMicros = 0;
unsigned long lastStatusPrint = 0;
bool isClientConnected = false;
uint8_t activeClientId = 0;
unsigned long totalSamplesSent = 0;

// =============================================================================
// WEBSOCKET EVENTS
// =============================================================================
void onWebSocketEvent(uint8_t num, WStype_t type, uint8_t *payload,
                      size_t length) {
  switch (type) {
  case WStype_CONNECTED:
    isClientConnected = true;
    activeClientId = num;
    digitalWrite(LED_PIN, LOW); // Turn ON LED when Python connects
    Serial.print("[INFO] Python / Streamlit client connected! Client ID: ");
    Serial.println(num);

    // Send initial handshake message
    wsServer.sendTXT(
        num, "{\"type\":\"INIT\",\"rate\":360,\"device\":\"ESP8266-AD8232\"}");
    break;

  case WStype_DISCONNECTED:
    if (num == activeClientId) {
      isClientConnected = false;
      digitalWrite(LED_PIN, HIGH); // Turn OFF LED
      Serial.print("[INFO] Client disconnected. Client ID: ");
      Serial.println(num);
    }
    break;

  case WStype_TEXT:
    if (strcmp((char *)payload, "PING") == 0) {
      wsServer.sendTXT(num, "PONG");
    }
    break;

  default:
    break;
  }
}

// =============================================================================
// HTTP HANDLERS
// =============================================================================
void handleHttpRoot() {
  String html = "<html><head><title>ESP8266 Smart ECG Node</title></head>";
  html += "<body style='font-family:sans-serif; background:#0F172A; "
          "color:#00F0FF; padding:30px;'>";
  html += "<h2>🫀 Smart ECG — ESP8266 Live Node</h2>";
  html += "<p><b>Status:</b> ONLINE</p>";
  html += "<p><b>Wi-Fi IP:</b> " + WiFi.localIP().toString() + "</p>";
  html += "<p><b>WebSocket Endpoint:</b> ws://" + WiFi.localIP().toString() +
          ":81</p>";
  html += "<p><b>Sampling Frequency:</b> " + String(SAMPLE_RATE_HZ) + " Hz</p>";
  html += "<p><b>Samples Transmitted:</b> " + String(totalSamplesSent) + "</p>";
  html += "<p><b>Client Connected:</b> " +
          String(isClientConnected ? "YES" : "NO") + "</p>";
  html += "</body></html>";
  httpServer.send(200, "text/html", html);
}

void handleHttpStatus() {
  StaticJsonDocument<200> doc;
  doc["status"] = "ONLINE";
  doc["ip"] = WiFi.localIP().toString();
  doc["ws_port"] = 81;
  doc["sample_rate"] = SAMPLE_RATE_HZ;
  doc["samples_sent"] = totalSamplesSent;
  doc["connected"] = isClientConnected;
  String jsonOutput;
  serializeJson(doc, jsonOutput);
  httpServer.send(200, "application/json", jsonOutput);
}

// =============================================================================
// SETUP
// =============================================================================
void setup() {
  Serial.begin(115200);
  delay(500);

  Serial.println("\n==========================================");
  Serial.println("  Smart ECG — ESP8266 AD8232 Firmware     ");
  Serial.println("==========================================");

  pinMode(ECG_PIN, INPUT);
  pinMode(LO_PLUS_PIN, INPUT);
  pinMode(LO_MINUS_PIN, INPUT);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, HIGH); // LED off initially

  // Connect to Wi-Fi
  Serial.print("[WIFI] Connecting to SSID: ");
  Serial.println(WIFI_SSID);

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 40) {
    delay(500);
    Serial.print(".");
    attempts++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\n[WIFI] Connected Successfully!");
    Serial.print("[WIFI] Assigned IP Address : http://");
    Serial.println(WiFi.localIP());
    Serial.print("[WIFI] WebSocket Server URL: ws://");
    Serial.print(WiFi.localIP());
    Serial.println(":81");
    Serial.println(
        "[INFO] Copy the above IP address into your Streamlit application.");
  } else {
    Serial.println("\n[ERROR] Wi-Fi connection failed!");
    Serial.println(
        "[INFO] Check your Wi-Fi SSID, Password, and router 2.4GHz network.");
  }

  // Start HTTP web server
  httpServer.on("/", handleHttpRoot);
  httpServer.on("/status", handleHttpStatus);
  httpServer.begin();
  Serial.println("[HTTP] Web server started on port 80");

  // Start WebSocket server
  wsServer.begin();
  wsServer.onEvent(onWebSocketEvent);
  Serial.println("[WS] WebSocket server started on port 81");
  Serial.println("==========================================\n");
}

// =============================================================================
// LOOP
// =============================================================================
void loop() {
  httpServer.handleClient();
  wsServer.loop();

  unsigned long currentMicros = micros();

  // High-precision sampling loop at 360 Hz
  if (currentMicros - lastSampleMicros >= SAMPLE_INTERVAL_US) {
    lastSampleMicros = currentMicros;

    // Check lead-off status
    bool isLeadOff = false;
    if (ENABLE_LEAD_OFF) {
      isLeadOff = (digitalRead(LO_PLUS_PIN) == HIGH ||
                   digitalRead(LO_MINUS_PIN) == HIGH);
    }

    // Read ADC sample (0 to 1023)
    int adcValue = isLeadOff ? 512 : analogRead(ECG_PIN);
    totalSamplesSent++;

    // Transmit data over WebSocket if a client is connected
    if (isClientConnected) {
      char packetBuffer[64];
      snprintf(packetBuffer, sizeof(packetBuffer),
               "{\"v\":%d,\"t\":%lu,\"lo\":%s}", adcValue, millis(),
               isLeadOff ? "true" : "false");
      wsServer.sendTXT(activeClientId, packetBuffer);
    }
  }

  // Periodic Serial Monitor status heartbeat every 5 seconds
  if (millis() - lastStatusPrint >= 5000) {
    lastStatusPrint = millis();
    if (WiFi.status() == WL_CONNECTED) {
      Serial.print("[STATUS] Running | IP: ");
      Serial.print(WiFi.localIP());
      Serial.print(" | Client: ");
      Serial.print(isClientConnected ? "Connected" : "Waiting...");
      Serial.print(" | Samples Transmitted: ");
      Serial.println(totalSamplesSent);
    } else {
      Serial.println("[STATUS] Wi-Fi disconnected! Reconnecting...");
      WiFi.reconnect();
    }
  }
}