// CU Parking - one positional MG90S, shared between entrance and exit.
#include <Servo.h>
Servo gateServo;
const int SERVO_PIN = 8;
const int CLOSED_ANGLE = 10;
const int OPEN_ANGLE = 100;
const unsigned long STEP_MS = 15;
const unsigned long HOLD_MS = 5000;
const int GATE_CLOSED = 0;
const int GATE_OPENING = 1;
const int GATE_OPEN = 2;
const int GATE_CLOSING = 3;
int gateState = GATE_CLOSED;
int currentAngle = CLOSED_ANGLE;
unsigned long lastStep = 0;
unsigned long openedAt = 0;

void setup() {
  Serial.begin(9600);
  gateServo.attach(SERVO_PIN);
  gateServo.write(CLOSED_ANGLE);
  pinMode(LED_BUILTIN, OUTPUT);
  digitalWrite(LED_BUILTIN, LOW);
}

void loop() {
  unsigned long now = millis();
  if (Serial.available() > 0) {
    char command = Serial.read();
    if (command == '?') Serial.println("CU_GATE_V1");
    if (command == '1') {
      Serial.println("ACK");
      digitalWrite(LED_BUILTIN, HIGH);
      if (gateState == GATE_OPEN) openedAt = now;
      else gateState = GATE_OPENING;
    }
  }
  if (gateState == GATE_OPEN && now - openedAt >= HOLD_MS) gateState = GATE_CLOSING;
  if (gateState != GATE_OPENING && gateState != GATE_CLOSING) return;
  if (now - lastStep < STEP_MS) return;
  lastStep = now;
  const int target = gateState == GATE_OPENING ? OPEN_ANGLE : CLOSED_ANGLE;
  if (currentAngle < target) ++currentAngle;
  else if (currentAngle > target) --currentAngle;
  gateServo.write(currentAngle);
  if (currentAngle == target) {
    if (gateState == GATE_OPENING) {
      gateState = GATE_OPEN;
      openedAt = now;
    } else {
      gateState = GATE_CLOSED;
      digitalWrite(LED_BUILTIN, LOW);
    }
  }
}
