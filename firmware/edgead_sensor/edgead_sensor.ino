#include <Arduino.h>
#include <cstring>

constexpr uint8_t SENSOR_PIN = 23;
constexpr uint8_t PASS_LED_PIN = 25;
constexpr uint8_t WARN_LED_PIN = 26;
constexpr unsigned long DEBOUNCE_MS = 35;
constexpr unsigned long REPLY_TIMEOUT_MS = 30000;
constexpr unsigned long RESULT_MS = 5000;
constexpr unsigned long BLINK_MS = 250;

enum class State { Idle, Waiting, Pass, Fail, Error, Busy, Timeout };
State state = State::Idle;
unsigned long stateSince = 0;

int rawSensor = HIGH;
int stableSensor = HIGH;
unsigned long sensorChangedAt = 0;

char reply[8];
size_t replyLength = 0;
bool discardReply = false;

void enterState(State next, unsigned long now) {
  state = next;
  stateSince = now;
}

void onReply(const char *line, unsigned long now) {
  if (state != State::Waiting) {
    return;
  }
  if (std::strcmp(line, "PASS") == 0) {
    enterState(State::Pass, now);
  } else if (std::strcmp(line, "FAIL") == 0) {
    enterState(State::Fail, now);
  } else if (std::strcmp(line, "ERROR") == 0) {
    enterState(State::Error, now);
  } else if (std::strcmp(line, "BUSY") == 0) {
    enterState(State::Busy, now);
  }
}

void readHost(unsigned long now) {
  while (Serial.available() > 0) {
    const char byte = static_cast<char>(Serial.read());
    if (byte == '\r') {
      continue;
    }
    if (byte == '\n') {
      if (!discardReply) {
        reply[replyLength] = '\0';
        onReply(reply, now);
      }
      replyLength = 0;
      discardReply = false;
    } else if (replyLength < sizeof(reply) - 1) {
      reply[replyLength++] = byte;
    } else {
      discardReply = true;
    }
  }
}

void readSensor(unsigned long now) {
  const int sample = digitalRead(SENSOR_PIN);
  if (sample != rawSensor) {
    rawSensor = sample;
    sensorChangedAt = now;
  }
  if (rawSensor == stableSensor || now - sensorChangedAt < DEBOUNCE_MS) {
    return;
  }
  stableSensor = rawSensor;
  if (stableSensor == LOW && state != State::Waiting && state != State::Timeout) {
    enterState(State::Waiting, now);
    Serial.println("TRIGGER");
  }
}

void showState(unsigned long now) {
  const unsigned long elapsed = now - stateSince;
  const bool blinkOn = (elapsed / BLINK_MS) % 2 == 0;
  const bool passOn = state == State::Pass
      || ((state == State::Waiting || state == State::Error) && blinkOn)
      || state == State::Timeout;
  const bool warnOn = state == State::Fail
      || (state == State::Busy && blinkOn)
      || (state == State::Error && !blinkOn) || state == State::Timeout;
  digitalWrite(PASS_LED_PIN, passOn ? HIGH : LOW);
  digitalWrite(WARN_LED_PIN, warnOn ? HIGH : LOW);
}

void setup() {
  pinMode(SENSOR_PIN, INPUT_PULLUP);
  pinMode(PASS_LED_PIN, OUTPUT);
  pinMode(WARN_LED_PIN, OUTPUT);
  digitalWrite(PASS_LED_PIN, LOW);
  digitalWrite(WARN_LED_PIN, LOW);
  rawSensor = digitalRead(SENSOR_PIN);
  sensorChangedAt = millis();
  Serial.begin(115200);
  Serial.println("READY");
}

void loop() {
  const unsigned long now = millis();
  if (state == State::Waiting && now - stateSince >= REPLY_TIMEOUT_MS) {
    // The line protocol has no IDs. Latch a timeout so a late reply can never
    // be mistaken for the result of a subsequent trigger.
    enterState(State::Timeout, now);
  } else if (state != State::Idle && state != State::Waiting
      && state != State::Timeout && now - stateSince >= RESULT_MS) {
    enterState(State::Idle, now);
  }

  readHost(now);
  readSensor(now);
  showState(now);
}
