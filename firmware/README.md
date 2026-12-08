# ESP32 感測器與警示燈

ESP32 偵測工件到位，透過 USB 序列埠通知邊緣電腦。邊緣電腦擷取影像、執行異常偵測，再回傳判定。以下接線以 **ESP32 DevKit（ESP32-WROOM-32）** 為例。其他 ESP32 型號可依腳位圖修改程式中的 GPIO 常數，並選用相應的 Arduino 板型。

## 接線

| 功能 | GPIO | 接法 |
| --- | --- | --- |
| 工件到位 | 23 | 常開按鈕接 GPIO 23 與 GND。感測器可用共地的 3.3 V 相容開漏輸出，拉低時觸發。程式啟用內部上拉。 |
| 通過指示燈 | 25 | GPIO 25 → 330 Ω 電阻 → 綠色 LED 正極。LED 負極接 GND。 |
| 警示燈 | 26 | GPIO 26 → 330 Ω 電阻 → 紅色 LED 正極。LED 負極接 GND。 |
| 主機連線 | USB | 使用可傳資料的 USB 線連接 Pi 4B 或 Jetson Thor。 |

GPIO 訊號須符合 3.3 V 電位。使用 5 V、12 V 或 24 V 感測器時，依感測器型號加上電平轉換或隔離模組，並確認輸出為低電位觸發。接線時先拔除 USB 電源。

## 燒錄

使用 Arduino IDE 開啟 [edgead_sensor.ino](edgead_sensor/edgead_sensor.ino)，安裝 Espressif 的 `esp32` 板卡套件，選擇 **ESP32 Dev Module** 和實際的序列埠，再上傳。

Arduino CLI 也可以編譯和燒錄。以下以 Linux 的 `/dev/ttyUSB0` 為例。板卡也可能出現在 `/dev/ttyACM0`。

```bash
esp32_index=https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli core update-index --additional-urls "$esp32_index"
arduino-cli core install esp32:esp32@2.0.17 --additional-urls "$esp32_index"
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/edgead_sensor
arduino-cli upload --fqbn esp32:esp32:esp32 --port /dev/ttyUSB0 firmware/edgead_sensor
```

板卡套件與 IDE 安裝細節見 [Espressif 官方文件](https://docs.espressif.com/projects/arduino-esp32/en/latest/installing.html)。

ESP32 Dev Module 的 Arduino Core 2.0.17 編譯已通過。程式使用 264,385 bytes 快閃儲存空間及 21,424 bytes 的全域變數記憶體。接線後需在板上完成下列實機確認。

## 通訊與燈號

速度為 115200 baud、8N1。每則 ASCII 訊息以 LF 結尾，亦接受 CRLF。感測輸入連續維持低電位 35 ms 後送出一次，放開後才會接受下一次觸發。

| 方向 | 訊息 | 指示 |
| --- | --- | --- |
| ESP32 → 主機 | `READY` | 開機完成，雙燈熄滅。 |
| ESP32 → 主機 | `TRIGGER` | 等待判定，綠燈閃爍。 |
| 主機 → ESP32 | `PASS` | 綠燈亮 5 秒。 |
| 主機 → ESP32 | `FAIL` | 紅燈亮 5 秒。 |
| 主機 → ESP32 | `ERROR` | 紅綠交替閃爍 5 秒。 |
| 主機 → ESP32 | `BUSY` | 紅燈閃爍 5 秒，可鬆開後再觸發。 |

每次只等待一個回覆。若 30 秒內沒有回覆，雙燈會長亮，ESP32 會忽略逾時回覆。確認服務已就緒後，按 ESP32 的 EN／RESET 鍵恢復觸發。第一次實機展示前先由 Dashboard 執行一次檢測，完成權重載入與模型校準。

## 實機確認

1. 先暫停 Dashboard 的串列連線，開啟序列監控器。按板上 EN／RESET，確認收到 `READY`。
2. 按下 GPIO 23 的測試按鈕，確認收到一行 `TRIGGER`。手動送出帶有換行的 `FAIL`，紅燈應維持 5 秒。
3. 關閉監控器，依 [邊緣部署說明](../deployment/README.md) 啟動 Dashboard 與串列橋接。測試正常、瑕疵與相機中斷三種情境，確認 Dashboard 與板上燈號相符。
