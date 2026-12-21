/*
  CU Parking · USB barrier (Arduino Uno + 2 × SG90 servo)

  The Flask server (backend/barrier.py) sends one line over the USB cable:
    OPEN ENTER   -> entrance arm goes up, stays up OPEN_MS, comes down
    OPEN EXIT    -> exit arm does the same
  Typing "e" or "x" in the Serial Monitor (9600 baud) does the same, for testing.

  Wiring (each servo has 3 wires):
    brown  -> GND
    red    -> 5V
    orange -> pin 9 (entrance) / pin 10 (exit)
  Optional LEDs (with a 220 Ω resistor each): green -> pin 7, red -> pin 8.
*/
#include <Servo.h>

const int ENTER_PIN = 9;
const int EXIT_PIN = 10;
const int GREEN_LED = 7;
const int RED_LED = 8;

const int CLOSED_ANGLE = 0;      // arm down; swap with OPEN_ANGLE if your arm moves the wrong way
const int OPEN_ANGLE = 90;       // arm up
const unsigned long OPEN_MS = 4000;   // how long the arm stays up
const int STEP_MS = 8;           // smaller = faster arm

struct Arm {
  Servo servo;
  int pin;
  const char *name;
  int angle;                 // where the arm is now
  int target;                // where it is going
  unsigned long closeAt;     // when to start lowering (0 = not waiting)
  unsigned long lastStep;
};

Arm arms[2] = {
  {Servo(), ENTER_PIN, "ENTER", CLOSED_ANGLE, CLOSED_ANGLE, 0, 0},
  {Servo(), EXIT_PIN, "EXIT", CLOSED_ANGLE, CLOSED_ANGLE, 0, 0},
};

String line;

void openArm(Arm &a) {
  a.target = OPEN_ANGLE;
  a.closeAt = millis() + OPEN_MS;   // a second car before closing just keeps it up longer
  Serial.print("OK ");
  Serial.println(a.name);
}

void handle(String cmd) {
  cmd.trim();
  cmd.toUpperCase();
  if (cmd == "OPEN ENTER" || cmd == "E") openArm(arms[0]);
  else if (cmd == "OPEN EXIT" || cmd == "X") openArm(arms[1]);
  else if (cmd == "PING") Serial.println("PONG");
  else if (cmd.length()) Serial.println("ERR " + cmd);
}

void setup() {
  Serial.begin(9600);
  pinMode(GREEN_LED, OUTPUT);
  pinMode(RED_LED, OUTPUT);
  for (Arm &a : arms) {
    a.servo.attach(a.pin);
    a.servo.write(CLOSED_ANGLE);
  }
  digitalWrite(RED_LED, HIGH);
  Serial.println("READY");          // the server waits for this after opening the port
}

void loop() {
  // read commands, one per line
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') { handle(line); line = ""; }
    else if (line.length() < 32) line += c;
  }

  unsigned long now = millis();
  bool anyUp = false;
  for (Arm &a : arms) {
    if (a.closeAt && (long)(now - a.closeAt) >= 0) { a.target = CLOSED_ANGLE; a.closeAt = 0; }
    if (a.angle != a.target && now - a.lastStep >= STEP_MS) {   // move one degree at a time: smooth arm
      a.angle += (a.target > a.angle) ? 1 : -1;
      a.servo.write(a.angle);
      a.lastStep = now;
    }
    if (a.angle != CLOSED_ANGLE) anyUp = true;
  }
  digitalWrite(GREEN_LED, anyUp ? HIGH : LOW);
  digitalWrite(RED_LED, anyUp ? LOW : HIGH);
}
