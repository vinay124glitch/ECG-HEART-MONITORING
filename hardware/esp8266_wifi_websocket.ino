/*
================================================================================
  ESP8266 + AD8232 ECG Firmware — MODE 2: WiFi WebSocket Server
  Smart ECG Analysis Platform v2.0
================================================================================
  Same hardware wiring as Serial mode (see esp8266_serial_ecg.ino).

  This firmware:
  1. Connects ESP8266 to your WiFi network
  2. Starts a WebSocket server on port 81
  3. Starts an HTTP server on port 80 (status page)
  4. Streams ECG samples as JSON over WebSocket at 360 Hz

  WebSocket Message Format (JSON, one per sample):
    { "v": 512, "t": 1234567, "lo": false }
    Where:
      v  = ADC value (0–1023)
      t  = millis() timestamp
      lo = lead-off detected (true/false)

  Required Libraries (install via Arduino Library Manager):
  • WebSockets by Markus Sattler  (version ≥ 2.3.0)
    → Search: "WebSockets" by "Markus Sattler"
  • ArduinoJson by Benoit Blanchon (version ≥ 6.0)
    → Search: "ArduinoJson"

  Arduino IDE Setup:
  1. Board    : "NodeMCU 1.0 (ESP-12E Module)"
  2. CPU Freq : 160 MHz (recommended for WiFi + WebSocket)
  3. Flash    : 4MB

  After uploading:
  • Open Serial Monitor at 115200 baud
  • Copy the IP address displayed
  • Enter it in the Streamlit dashboard under ESP8266 WiFi settings

  Author  : Smart ECG Engineering Team
  License : MIT (Educational Use)
================================================================================
*/

#include <ESP8266WiFi.h>
#include <ESP8266WebServer.h>
#include <WebSocketsServer.h>
#include <ArduinoJson.h>

// ─── WiFi Credentials ─────────────────────────────────────────────────
// TODO: Replace with your actual WiFi SSID and password
const char* WIFI_SSID     = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

// ─── Pin Definitions ──────────────────────────────────────────────────
#define ECG_PIN     A0    // AD8232 analog output
#define LO_PLUS     D1    // Lead-off detection +
#define LO_MINUS    D2    // Lead-off detection -
#define LED_PIN     D4    // Built-in LED (active LOW on NodeMCU)

// ─── Server Instances ─────────────────────────────────────────────────
ESP8266WebServer httpServer(80);
WebSocketsServer wsServer(81);

// ─── Sampling Configuration ───────────────────────────────────────────
#define SAMPLE_RATE_HZ    360
#define SAMPLE_INTERVAL   (1000000UL / SAMPLE_RATE_HZ)   // µs

// ─── State ────────────────────────────────────────────────────────────
unsigned long lastSampleTime   = 0;
unsigned long lastHeartbeatTime= 0;
bool          clientConnected  = false;
uint8_t       connectedClientId= 0;
unsigned long sampleCount      = 0;

// ─── HTTP Status Page ─────────────────────────────────────────────────
const char STATUS_PAGE[] PROGMEM = R"rawhtml(
<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <title>Smart ECG — ESP8266</title>
  <meta http-equiv="refresh" content="5">
  <style>
    body { font-family: monospace; background:#0a0f1d; color:#00f0ff;
           display:flex; justify-content:center; padding:40px; }
    .box { border:1px solid #00f0ff44; border-radius:12px; padding:24px;
           max-width:460px; width:100%; }
    h2 { color:#fff; margin-top:0; }
    .ok { color:#00ff9d; }
    .warn { color:#ffaa00; }
  </style>
</head>
<body>
<div class="box">
  <h2>&#x1F493; Smart ECG — ESP8266 Node</h2>
  <p><b>Status:</b> <span class="ok">ONLINE</span></p>
  <p><b>WebSocket Port:</b> 81</p>
  <p><b>Sample Rate:</b> 360 Hz</p>
  <p><b>Connect from Python:</b><br>
     <code style="color:#ffaa00">ws://)</rawhtml";

void handleRoot() {
  String page = FPSTR(STATUS_PAGE);
  page += WiFi.localIP().toString();
  page += ":81</code></p></div></body></html>";
  httpServer.send(200, "text/html", page);
}

void handleStatus() {
  StaticJsonDocument<128> doc;
  doc["ip"]         = WiFi.localIP().toString();
  doc["ws_port"]    = 81;
  doc["sample_rate"]= SAMPLE_RATE_HZ;
  doc["samples"]    = sampleCount;
  doc["connected"]  = clientConnected;
  String out;
  serializeJson(doc, out);
  httpServer.send(200, "application/json", out);
}

// ─── WebSocket Event Handler ───────────────────────────────────────────
void onWebSocketEvent(uint8_t clientId, WStype_t type,
                      uint8_t* payload, size_t length) {
  switch (type) {
    case WStype_CONNECTED:
      clientConnected   = true;
      connectedClientId = clientId;
      digitalWrite(LED_PIN, LOW);   // LED ON when client connected
      Serial.print("[WS] Client connected: ");
      Serial.println(clientId);
      // Send handshake
      wsServer.sendTXT(clientId, "{\"type\":\"INIT\","
                                 "\"rate\":360,"
                                 "\"device\":\"ESP8266-AD8232\"}");
      break;

    case WStype_DISCONNECTED:
      if (clientId == connectedClientId) {
        clientConnected = false;
        digitalWrite(LED_PIN, HIGH);  // LED OFF
        Serial.print("[WS] Client disconnected: ");
        Serial.println(clientId);
      }
      break;

    case WStype_TEXT:
      // Handle commands from Python
      if (strcmp((char*)payload, "PING") == 0) {
        wsServer.sendTXT(clientId, "PONG");
      }
      break;

    default:
      break;
  }
}

// ─── Setup ────────────────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);
  Serial.println("\n\n=== Smart ECG ESP8266 WiFi Node ===");

  pinMode(LO_PLUS,  INPUT);
  pinMode(LO_MINUS, INPUT);
  pinMode(LED_PIN,  OUTPUT);
  digitalWrite(LED_PIN, HIGH);  // LED off initially

  // Connect to WiFi
  Serial.print("Connecting to WiFi: ");
  Serial.println(WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 30) {
    delay(500);
    Serial.print(".");
    attempts++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\nWiFi CONNECTED!");
    Serial.print("IP Address : http://");
    Serial.println(WiFi.localIP());
    Serial.print("WebSocket  : ws://");
    Serial.print(WiFi.localIP());
    Serial.println(":81");
  } else {
    Serial.println("\nWiFi FAILED — check credentials.");
  }

  // Start HTTP server
  httpServer.on("/",       handleRoot);
  httpServer.on("/status", handleStatus);
  httpServer.begin();
  Serial.println("HTTP server started on port 80");

  // Start WebSocket server
  wsServer.begin();
  wsServer.onEvent(onWebSocketEvent);
  Serial.println("WebSocket server started on port 81");
  Serial.println("===================================\n");
}

// ─── Loop ─────────────────────────────────────────────────────────────
void loop() {
  httpServer.handleClient();
  wsServer.loop();

  unsigned long now = micros();

  if (now - lastSampleTime >= SAMPLE_INTERVAL) {
    lastSampleTime = now;

    bool leadOff = (digitalRead(LO_PLUS) == HIGH || digitalRead(LO_MINUS) == HIGH);
    int  ecgVal  = leadOff ? 0 : analogRead(ECG_PIN);

    sampleCount++;

    // Only broadcast if a client is connected (save bandwidth/CPU)
    if (clientConnected) {
      // Build compact JSON — avoid ArduinoJson overhead at 360Hz
      char buf[64];
      snprintf(buf, sizeof(buf),
               "{\"v\":%d,\"t\":%lu,\"lo\":%s}",
               ecgVal, millis(), leadOff ? "true" : "false");
      wsServer.sendTXT(connectedClientId, buf);
    }
  }

  // Heartbeat LED blink every 2s when idle
  if (!clientConnected && millis() - lastHeartbeatTime > 2000) {
    lastHeartbeatTime = millis();
    digitalWrite(LED_PIN, LOW);
    delay(50);
    digitalWrite(LED_PIN, HIGH);
  }
}
