/*
  ===================================================================
   SignalSense – AI Smart Traffic Lab  ·  ESP32 sketch
   Designed & developed by CognoSpace
  ===================================================================
   Works with index.html (Web Bluetooth, Chrome / Edge).
   Same Bluetooth name, UUIDs and commands as the UNO R4 WiFi version.

   HARDWARE  (ESP32 DevKit / ESP32-WROOM-32, 30 or 38 pins)
   ------------------------------------------------------------------
   Traffic LEDs (each with a 220 Ω resistor to GND)
     RED    -> GPIO 18
     GREEN  -> GPIO 19   (blinks during the yellow time, as there is no yellow LED)
   TM1637 4-digit display
     CLK -> GPIO 17     DIO -> GPIO 16     VCC -> 3V3     GND -> GND
     !! Use 3V3, NOT 5V: the module pulls CLK/DIO up to its VCC and
        ESP32 pins are not 5 V tolerant.
   Servo (signal wire)  – 1 servo
     "Main gate" -> GPIO 25  (open on GREEN/YELLOW, closed on RED)
     Commands from the app for a second servo are ignored.
   Power the servo from an external 5 V supply, never from the 3V3 pin.
   Connect the supply GND to ESP32 GND.

   Do not use GPIO 6-11 (the old D6, D7, D9, D10): on the ESP32 they are
   wired to the internal flash chip and the board will crash.

   LIBRARIES (Arduino IDE -> Tools -> Manage Libraries)
     - ESP32Servo           (by Kevin Harrington / John K. Bennett)
     - TM1637               (by Avishay Orpaz)
     BLE and EEPROM come with the ESP32 board package.
   Board: "ESP32 Dev Module". The ESP32-S2 has no Bluetooth; the S3 / C3
   need different pin numbers below.

   COMMANDS FROM THE APP (text, one per write)
     CFG,green,yellow,red,max      light times in seconds, max = cap
     SRV,i,open,close,mode         i = 0, angles 0..180 (mode is not used with one servo)
     ADD,R,sec  / ADD,G,sec        add seconds to the current red / green
     GO,R / GO,Y / GO,G            jump to a colour now
     SET,R|Y|G,sec                 jump to a colour with exactly this many seconds left
                                   (sent when the app connects, so the display matches the screen)
     RUN,0 / RUN,1                 pause / resume
     HOLD,sec                      a car jumped the red light and is still past the line:
                                   keep RED (gate shut) and add sec seconds. The app sends it every
                                   second; if it stops coming for 2.5 s, normal timing comes back.
     REL                           the car went back: stop holding; red finishes, never longer than "max"
     SLEEP,1 / SLEEP,0             camera off: signal OFF (no lights, blank display, gates closed, timer
                                   paused) / camera on: carry on where it stopped
     TST,i,angle                   move a servo for 1.5 s to test it
     SAVE                          store settings in flash (kept after power off)
     HELLO                         ask for status
   STATUS TO THE APP (notify):  S,<R|Y|G>,<seconds left>,<paused 0|1>,<off 0|1>
  ===================================================================
*/
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>
#include <ESP32Servo.h>
#include <TM1637Display.h>
#include <EEPROM.h>

/* ---------- pins ---------- */
const uint8_t PIN_RED = 18, PIN_GRN = 19;
const uint8_t PIN_CLK = 17, PIN_DIO = 16;
const uint8_t NUM_SERVOS = 1;
const uint8_t SERVO_PINS[NUM_SERVOS] = {25};
const int SERVO_MIN_US = 544, SERVO_MAX_US = 2400;   // same pulse range as the Arduino Servo library

/* ---------- Bluetooth (must match index.html) ---------- */
#define SVC_UUID  "19b10000-e8f2-537e-4f6c-d104768a1214"
#define CMD_UUID  "19b10001-e8f2-537e-4f6c-d104768a1214"
#define STAT_UUID "19b10002-e8f2-537e-4f6c-d104768a1214"

BLEServer *bleServer = nullptr;
BLECharacteristic *cmdChar = nullptr;
BLECharacteristic *statChar = nullptr;

/* BLE callbacks run in a different task from loop(). They only store what
   happened here; loop() does the real work, so lights, servos and display
   are only ever touched from one task. */
struct CmdMsg { char text[65]; };
QueueHandle_t cmdQueue = nullptr;
volatile bool bleConnected = false;
volatile bool connectEvent = false;
volatile bool disconnectEvent = false;
unsigned long advertiseAt = 0;   // when to start advertising again (0 = not waiting)

TM1637Display display(PIN_CLK, PIN_DIO);
Servo servos[NUM_SERVOS];

/* ---------- types (kept at the top so the Arduino IDE prototypes compile) ---------- */
enum Phase : uint8_t { GREEN, YELLOW, RED };

/* ---------- settings (saved in flash through the EEPROM library) ---------- */
struct Config {
  uint16_t magic;
  uint8_t green, yellow, red, maxPhase;
  uint8_t sOpen[NUM_SERVOS], sClose[NUM_SERVOS], sMode[NUM_SERVOS];   // sMode: 0 = same as main, 1 = opposite
};
const uint16_t MAGIC = 0x5A23;   // changed when the settings layout changes
Config cfg;

void defaultConfig() {
  cfg.magic = MAGIC; cfg.green = 15; cfg.yellow = 3; cfg.red = 15; cfg.maxPhase = 60;
  for (int i = 0; i < NUM_SERVOS; i++) { cfg.sOpen[i] = 90; cfg.sClose[i] = 0; cfg.sMode[i] = (i == 0) ? 0 : 1; }
}

/* ---------- traffic state ---------- */
Phase phase = GREEN;
unsigned long phaseStart = 0, phaseEnd = 0;
bool paused = false;
unsigned long pausedLeft = 0;
unsigned long testUntil = 0;
unsigned long holdUntil = 0;     // red is held while this is in the future
bool sleeping = false;           // camera off in the app → signal switched off
unsigned long sleepLeft = 0;
unsigned long lastNotify = 0, lastShow = 0;
String lastStatus = "";
int lastShown = -1;

char phaseChar(Phase p) { return p == RED ? 'R' : (p == YELLOW ? 'Y' : 'G'); }
unsigned long phaseMs(Phase p) {
  uint8_t s = (p == GREEN) ? cfg.green : (p == YELLOW ? cfg.yellow : cfg.red);
  return (unsigned long)s * 1000UL;
}

/* green: steady on GREEN, blinking on YELLOW (no yellow LED), off on RED */
const unsigned long BLINK_MS = 250;
void updateGreenLed() {
  bool on = (phase == GREEN) || (phase == YELLOW && (millis() / BLINK_MS) % 2 == 0);
  digitalWrite(PIN_GRN, on ? HIGH : LOW);
}

/* lights + gate follow the current colour */
void applyOutputs() {
  if (sleeping) {                              // signal OFF: no lights, gate closed
    digitalWrite(PIN_RED, LOW); digitalWrite(PIN_GRN, LOW);
    for (int i = 0; i < NUM_SERVOS; i++) servos[i].write(cfg.sClose[i]);
    return;
  }
  digitalWrite(PIN_RED, phase == RED);
  updateGreenLed();
  bool mainOpen = (phase != RED);              // main gate: open on green & yellow
  for (int i = 0; i < NUM_SERVOS; i++) {
    bool open = (i == 0 || cfg.sMode[i] == 0) ? mainOpen : !mainOpen;
    servos[i].write(open ? cfg.sOpen[i] : cfg.sClose[i]);
  }
}

void enterPhase(Phase p) {
  phase = p;
  holdUntil = 0;
  phaseStart = millis();
  phaseEnd = phaseStart + phaseMs(p);
  if (paused) pausedLeft = phaseMs(p);
  applyOutputs();
}

void nextPhase() {
  if (phase == GREEN) enterPhase(YELLOW);
  else if (phase == YELLOW) enterPhase(RED);
  else enterPhase(GREEN);
}

int secondsLeft() {
  long ms = sleeping ? (long)sleepLeft : paused ? (long)pausedLeft : (long)(phaseEnd - millis());
  if (ms < 0) ms = 0;
  return (int)((ms + 999) / 1000);
}

/* add time to the current light, never beyond the "max" cap */
void addTime(Phase p, int sec) {
  if (p != phase || sec <= 0) return;
  unsigned long add = (unsigned long)sec * 1000UL;
  if (paused) { pausedLeft += add; return; }
  unsigned long cap = phaseStart + (unsigned long)cfg.maxPhase * 1000UL;
  unsigned long target = phaseEnd + add;
  if ((long)(target - cap) > 0) target = cap;
  if ((long)(target - phaseEnd) > 0) phaseEnd = target;
}

void sendStatus(bool force) {
  String s = "S,";
  s += phaseChar(phase); s += ','; s += secondsLeft(); s += ','; s += (paused ? '1' : '0'); s += ','; s += (sleeping ? '1' : '0');
  if (force || s != lastStatus || millis() - lastNotify > 1000) {
    lastStatus = s; lastNotify = millis();
    if (statChar) {
      statChar->setValue((uint8_t *)s.c_str(), s.length());
      if (bleConnected) statChar->notify();
    }
  }
}

/* ---------- saved settings ---------- */
void loadConfig() {
  EEPROM.get(0, cfg);
  if (cfg.magic != MAGIC || cfg.green == 0 || cfg.red == 0) defaultConfig();
}
void saveConfig() {
  EEPROM.put(0, cfg);
  if (!EEPROM.commit()) Serial.println("Saving settings failed!");   // the ESP32 only writes to flash on commit()
}

/* ---------- display ---------- */
const uint8_t SEG_SS[] = { 0x6D, 0x6D, 0x00, 0x00 };   // "SS" boot splash
void showTime() {
  if (sleeping) { if (lastShown != -1) { display.clear(); lastShown = -1; } return; }
  int s = secondsLeft();
  if (s == lastShown && millis() - lastShow < 1000) return;
  lastShown = s; lastShow = millis();
  if (s > 9999) s = 9999;
  display.showNumberDec(s, false);                     // right-aligned seconds
}

/* ---------- command parser ---------- */
int splitInts(const String &s, int *out, int maxN) {   // reads numbers after the first comma
  int n = 0, start = s.indexOf(',') + 1;
  while (start > 0 && n < maxN) {
    int c = s.indexOf(',', start);
    String part = (c < 0) ? s.substring(start) : s.substring(start, c);
    out[n++] = part.toInt();
    if (c < 0) break;
    start = c + 1;
  }
  return n;
}

void handleCommand(String s) {
  s.trim();
  if (s.length() == 0) return;
  Serial.print("CMD: "); Serial.println(s);
  int v[6];

  if (s.startsWith("SLEEP")) {
    bool off = s.charAt(6) == '1';
    if (off && !sleeping) {
      sleepLeft = paused ? pausedLeft : ((long)(phaseEnd - millis()) > 0 ? phaseEnd - millis() : 0);
      sleeping = true; holdUntil = 0; applyOutputs(); display.clear(); lastShown = -2;
    } else if (!off && sleeping) {
      sleeping = false;
      if (paused) pausedLeft = sleepLeft; else phaseEnd = millis() + sleepLeft;
      applyOutputs(); lastShown = -2;
    }
    sendStatus(true);
    return;
  }
  if (sleeping && !s.startsWith("CFG") && !s.startsWith("SRV") && s != "SAVE" && s != "HELLO") { sendStatus(true); return; }

  if (s.startsWith("CFG")) {
    if (splitInts(s, v, 4) == 4) {
      cfg.green = constrain(v[0], 1, 250); cfg.yellow = constrain(v[1], 1, 250);
      cfg.red = constrain(v[2], 1, 250);   cfg.maxPhase = constrain(v[3], 5, 250);
    }
  } else if (s.startsWith("SRV")) {
    if (splitInts(s, v, 4) == 4 && v[0] >= 0 && v[0] < NUM_SERVOS) {
      cfg.sOpen[v[0]] = constrain(v[1], 0, 180);
      cfg.sClose[v[0]] = constrain(v[2], 0, 180);
      cfg.sMode[v[0]] = (v[0] == 0) ? 0 : (v[3] ? 1 : 0);
      applyOutputs();
    }
  } else if (s.startsWith("ADD,")) {
    char c = s.charAt(4);
    int sec = s.substring(6).toInt();
    addTime(c == 'R' ? RED : (c == 'G' ? GREEN : YELLOW), sec);
  } else if (s.startsWith("SET,")) {
    char c = s.charAt(4);
    int sec = s.substring(6).toInt(); if (sec < 1) sec = 1;
    phase = (c == 'R' ? RED : (c == 'Y' ? YELLOW : GREEN));
    holdUntil = 0; phaseStart = millis();
    if (paused) pausedLeft = (unsigned long)sec * 1000UL; else phaseEnd = millis() + (unsigned long)sec * 1000UL;
    applyOutputs();
  } else if (s.startsWith("GO,")) {
    char c = s.charAt(3);
    enterPhase(c == 'R' ? RED : (c == 'Y' ? YELLOW : GREEN));
  } else if (s.startsWith("RUN,")) {
    bool run = s.charAt(4) == '1';
    if (!run && !paused) { paused = true; pausedLeft = (long)(phaseEnd - millis()) > 0 ? phaseEnd - millis() : 0; }
    else if (run && paused) { paused = false; phaseEnd = millis() + pausedLeft; }
  } else if (s.startsWith("HOLD")) {
    if (phase == RED) {
      holdUntil = millis() + 2500;
      int sec = s.substring(5).toInt(); if (sec < 0) sec = 0;
      unsigned long add = (unsigned long)sec * 1000UL;
      if (paused) pausedLeft += add; else phaseEnd += add;
    }
  } else if (s == "REL") {
    if (phase == RED) {
      holdUntil = 0;
      unsigned long cap = (unsigned long)cfg.maxPhase * 1000UL;
      if (paused) { if (pausedLeft > cap) pausedLeft = cap; }
      else if ((long)(phaseEnd - millis()) > (long)cap) phaseEnd = millis() + cap;
    }
  } else if (s.startsWith("TST")) {
    if (splitInts(s, v, 2) == 2 && v[0] >= 0 && v[0] < NUM_SERVOS) {
      servos[v[0]].write(constrain(v[1], 0, 180));
      testUntil = millis() + 1500;
    }
  } else if (s == "SAVE") {
    saveConfig();
  }
  lastShown = -2;      // show the new time on the 4-digit display straight away
  showTime();
  sendStatus(true);
}

/* ---------- Bluetooth callbacks (BLE task: store the event only) ---------- */
class CmdCallbacks : public BLECharacteristicCallbacks {
  void onWrite(BLECharacteristic *c) override {
    CmdMsg m;
    auto value = c->getValue();          // String or std::string, depending on the ESP32 core version
    strlcpy(m.text, value.c_str(), sizeof(m.text));
    xQueueSend(cmdQueue, &m, pdMS_TO_TICKS(50));
  }
};
class ServerCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer *s) override { bleConnected = true; connectEvent = true; }
  void onDisconnect(BLEServer *s) override { bleConnected = false; disconnectEvent = true; }
};

void setupBluetooth() {
  cmdQueue = xQueueCreate(20, sizeof(CmdMsg));
  BLEDevice::init("SignalSense");

  bleServer = BLEDevice::createServer();
  bleServer->setCallbacks(new ServerCallbacks());
  BLEService *svc = bleServer->createService(SVC_UUID);

  cmdChar = svc->createCharacteristic(CMD_UUID,
      BLECharacteristic::PROPERTY_WRITE | BLECharacteristic::PROPERTY_WRITE_NR);
  cmdChar->setCallbacks(new CmdCallbacks());

  statChar = svc->createCharacteristic(STAT_UUID,
      BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_NOTIFY);
  statChar->addDescriptor(new BLE2902());        // lets the browser switch notifications on
  sendStatus(true);

  svc->start();
  BLEAdvertising *adv = BLEDevice::getAdvertising();
  adv->addServiceUUID(SVC_UUID);
  adv->setScanResponse(true);                    // UUID + name do not fit in one packet
  BLEDevice::startAdvertising();
}

/* handle what the BLE task reported */
void pollBluetooth() {
  if (connectEvent) {
    connectEvent = false;
    advertiseAt = 0;
    Serial.println("Connected");
    sendStatus(true);
  }
  if (disconnectEvent) {
    disconnectEvent = false;
    Serial.println("Disconnected – still running on its own");
    advertiseAt = millis() + 500;                // give the BLE stack a moment to clean up
  }
  if (advertiseAt && (long)(millis() - advertiseAt) >= 0) {
    advertiseAt = 0;
    if (!bleConnected) BLEDevice::startAdvertising();
  }
  CmdMsg m;
  while (xQueueReceive(cmdQueue, &m, 0) == pdTRUE) handleCommand(String(m.text));
}

/* ---------- setup / loop ---------- */
void setup() {
  Serial.begin(115200);
  pinMode(PIN_RED, OUTPUT); pinMode(PIN_GRN, OUTPUT);
  display.setBrightness(5);
  display.setSegments(SEG_SS);

  if (!EEPROM.begin(sizeof(Config))) Serial.println("EEPROM failed to start!");
  loadConfig();
  for (int i = 0; i < NUM_SERVOS; i++) {
    servos[i].setPeriodHertz(50);
    servos[i].attach(SERVO_PINS[i], SERVO_MIN_US, SERVO_MAX_US);
  }

  // LED self-test
  digitalWrite(PIN_RED, HIGH); delay(200); digitalWrite(PIN_GRN, HIGH); delay(300);

  setupBluetooth();
  Serial.println("SignalSense ready – open index.html and press Connect Arduino");
  enterPhase(GREEN);
}

void loop() {
  pollBluetooth();
  delay(1);                                      // let other ESP32 tasks run

  if (sleeping) { showTime(); if (millis() - lastNotify > 250) sendStatus(false); return; }   // switched off: nothing moves

  bool holding = (phase == RED) && holdUntil && (long)(holdUntil - millis()) > 0;
  if (holding && !paused && (long)(phaseEnd - millis()) < 1000) phaseEnd = millis() + 1000;   // never let red finish while held
  if (!paused && (long)(millis() - phaseEnd) >= 0) nextPhase();

  updateGreenLed();                              // keeps the green LED blinking during yellow

  if (testUntil && (long)(millis() - testUntil) >= 0) { testUntil = 0; applyOutputs(); }

  showTime();
  if (millis() - lastNotify > 250) sendStatus(false);
}
