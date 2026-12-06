# Shrey Singh (84334531)

# Time-Series Modelling with Deep Learning: Transformer Classification and LSTM Forecasting

CMPE 401 – Instructor-defined Project 2
Understand, Organize Time Series Modelling Benchmark for Classification and Forecasting

![LSTM forecast example](results/lstm/E0_prediction_1.png)

*A 12-hour temperature forecast from my LSTM: past temperature (blue), true value (red) and prediction (green).*

## Contents

- [1: Objective](#1-objective)
- [2: Datasets and models](#2-datasets-and-models)
- [3: How to run](#3-how-to-run)
- [4: Baseline results (Task 1)](#4-baseline-results-task-1)
- [5: Experiments on the LSTM (Task 2)](#5-experiments-on-the-lstm-task-2)
- [6: Improvement](#6-improvement)
- [7: Questions (Task 4)](#7-questions-task-4)
- [8: Findings and limitations](#8-findings-and-limitations)

## 1: Objective

Time-series data comes up in weather monitoring, industrial sensors, health signals, traffic and many other areas. This project looks at two common tasks using two official Keras examples:

- **Classification:** a Transformer looks at an engine sensor recording and decides if it is normal or faulty.
- **Forecasting:** an LSTM looks at past weather and predicts the temperature 12 hours later.

I ran both examples as given (Task 1), then picked the LSTM and tested four changes, one at a time, to see what improves it (Task 2). This README is the summary of the results (Task 3) and answers the project questions (Task 4). I didn't build a new model or dataset.

## 2: Datasets and models

**FordA (Transformer).** Engine noise recordings, each 500 readings from one sensor, with 2 classes (normal or faulty). 2,880 recordings for training, 721 for validation and 1,320 for testing.

**Jena Climate (LSTM).** Weather data recorded every 10 minutes from 2009 to 2016 in Germany. The notebook uses 7 measurements, such as pressure, temperature and wind speed. The first 71.5 % (2009 to 2014) is for training and the rest is for validation. The split is by time, so the model never trains on the future. Each input is the last 5 days, taken once per hour (120 steps), and the target is the temperature 12 hours later.

![Jena raw features](results/lstm/jena_raw_features.png)

*All 14 Jena measurements from 2009 to 2016, plotted by the notebook. The yearly cycle in temperature is easy to see.*

**How the Transformer works.** It looks at the whole sequence at once. Self-attention lets each time step compare itself with every other step and decide which ones matter. It has 4 attention blocks, then a pooling layer and dense layers that output the chance of each class.

**How the LSTM works.** It reads the data one hour at a time and keeps a memory. At each step, gates decide what to forget, what to keep and what to pass on. At the end, a dense layer turns the memory into a temperature forecast.

| | Transformer | LSTM |
|---|---|---|
| Task | Classification | Forecasting |
| Input | 500 steps × 1 sensor | 120 hours × 7 weather features |
| Output | Normal or faulty | Temperature in 12 hours |
| Reads the data | All steps at once | One step at a time |
| Parameters | 29,258 | 5,153 |
| Learning rate / batch size | 0.0001 / 64 | 0.001 / 256 |
| Max epochs | 150 | 10 |
| Loss | Cross-entropy | Mean squared error |
| Measured by | Test accuracy | Validation loss (lower is better) |

Both use the Adam optimizer and early stopping, which ends training when the validation loss stops improving. The LSTM's validation loss is in normalised units: 0.12 is roughly a 3 °C error. Everything was run on Google Colab with a T4 GPU.

## 3: How to run

```
notebooks/
  1_transformer_baseline.ipynb     Task 1: Transformer
  2_lstm_E0_baseline.ipynb         Task 1: LSTM baseline
  2_lstm_E1_hidden64.ipynb         Task 2: hidden size 64
  2_lstm_E2_stacked2.ipynb         Task 2: two LSTM layers
  2_lstm_E3_past360.ipynb          Task 2: 2.5 days (60 h) of input, final model
  2_lstm_E4_lr2e-3.ipynb           Task 2: learning rate 0.002
results/lstm/                      results table (benchmark.csv) and every plot from the LSTM notebooks:
                                   raw data, loss curves and example forecasts for E0 to E4
```

1. Open the official notebook in Google Colab: [Transformer](https://colab.research.google.com/github/keras-team/keras-io/blob/master/examples/timeseries/ipynb/timeseries_classification_transformer.ipynb) or [LSTM](https://colab.research.google.com/github/keras-team/keras-io/blob/master/examples/timeseries/ipynb/timeseries_weather_forecasting.ipynb).
2. Set the runtime to T4 GPU.
3. For an LSTM experiment, change the one line in the table below.
4. Click Runtime → Restart session and run all. The data downloads automatically.

| Run | Change |
|---|---|
| E0 | None (official code) |
| E1 | `LSTM(32)` → `LSTM(64)` |
| E2 | One LSTM layer → `LSTM(32, return_sequences=True)` followed by `LSTM(32)` |
| E3 | `past = 720` → `past = 360` (5 days → 2.5 days of history) |
| E4 | `learning_rate = 0.001` → `learning_rate = 0.002` |

The notebooks are saved with all their outputs. I didn't save the trained models, since each one retrains in 2 to 14 minutes with these steps.

## 4: Baseline results (Task 1)

Both notebooks ran without errors.

| Model | Epochs run | Result | Official result | Training time |
|---|---|---|---|---|
| Transformer | 52 of 150 | 51.6 % test accuracy | ~85 % | 14 min |
| LSTM (E0) | 10 of 10 | 0.1287 validation loss (~3 °C) | Trains normally | 2.5 min |

**Transformer.** The model didn't learn. The loss stayed at 0.693, which is what you get from guessing 50/50, and it predicted the same class for every recording. Training stopped at epoch 52 because the validation loss stopped improving for 10 epochs. I found two reasons, both because FordA has only one sensor channel:

- **Layer normalisation** normalises across channels. With only one channel, it always outputs the same value, so it erases what each block learned.
- **The pooling layer** averages all 500 time steps into one number. Every recording ends up with almost the same number, so the model can't tell them apart.

The official ~85 % matches a version that keeps all 500 values after pooling. I kept the code as given, because Task 1 is to reproduce the baseline.

**LSTM.** It trained properly. Validation loss went from 0.154 to 0.129 and was still going down at epoch 10. It didn't overfit: validation loss kept improving, and the gap to training loss stayed small (0.028). ![E0 loss curve](results/lstm/E0_loss_curve.png)

The notebook also shows five example forecasts. Most were close to the true value. The second one missed by about 5 °C, because the temperature jumped up right at the end of the input and the model followed the earlier downward trend.

| | | |
|---|---|---|
| ![](results/lstm/E0_prediction_1.png) | ![](results/lstm/E0_prediction_2.png) | ![](results/lstm/E0_prediction_3.png) |
| ![](results/lstm/E0_prediction_4.png) | ![](results/lstm/E0_prediction_5.png) | |

## 5: Experiments on the LSTM (Task 2)

I chose the LSTM. For each experiment I copied the baseline notebook and changed **one line**, so any difference comes from that change. All four changes are from the list in the project brief. Since each was run once, I count differences under about ±0.005 as "about the same".

| Run | Change | Parameters | Best val loss | vs baseline | Result |
|---|---|---|---|---|---|
| E0 | Baseline | 5,153 | 0.1287 | | |
| E1 | Hidden size 32 → 64 | 18,497 | 0.1280 | −0.5 % | Same |
| E2 | Two LSTM layers | 13,473 | 0.1330 | +3.3 % | Slightly worse |
| E3 | Input 5 days → 2.5 days | 5,153 | **0.1205** | **−6.4 %** | **Better** |
| E4 | Learning rate 0.001 → 0.002 | 5,153 | 0.1337 | +3.9 % | Worse |

| E1: hidden size 64 | E2: two layers |
|---|---|
| ![E1](results/lstm/E1_loss_curve.png) | ![E2](results/lstm/E2_loss_curve.png) |
| **E3: 2.5 days of input** | **E4: learning rate 0.002** |
| ![E3](results/lstm/E3_loss_curve.png) | ![E4](results/lstm/E4_loss_curve.png) |

- **E1, bigger LSTM:** same result with 3.6 times more parameters. The start was bumpy, and it almost stopped early.
- **E2, two layers:** slightly worse. It fit the training data better but not the new data, and it was slower.
- **E3, shorter input:** the only change that helped. It was better than the baseline at every epoch.
- **E4, higher learning rate:** worse at every epoch. The steps were too big, so the model kept overshooting.

<details>
<summary><b>Example forecasts from E1, E2 and E4</b> (click to open)</summary>

E1, E2 and E4 use the same 5-day input as the baseline, so their five examples are the same validation windows as the baseline forecasts in Task 1 and can be compared one to one. E3's examples are shown in the Improvement section.

**E1: hidden size 64**

| | | |
|---|---|---|
| ![](results/lstm/E1_prediction_1.png) | ![](results/lstm/E1_prediction_2.png) | ![](results/lstm/E1_prediction_3.png) |
| ![](results/lstm/E1_prediction_4.png) | ![](results/lstm/E1_prediction_5.png) | |

**E2: two LSTM layers**

| | | |
|---|---|---|
| ![](results/lstm/E2_prediction_1.png) | ![](results/lstm/E2_prediction_2.png) | ![](results/lstm/E2_prediction_3.png) |
| ![](results/lstm/E2_prediction_4.png) | ![](results/lstm/E2_prediction_5.png) | |

**E4: learning rate 0.002**

| | | |
|---|---|---|
| ![](results/lstm/E4_prediction_1.png) | ![](results/lstm/E4_prediction_2.png) | ![](results/lstm/E4_prediction_3.png) |
| ![](results/lstm/E4_prediction_4.png) | ![](results/lstm/E4_prediction_5.png) | |

</details>

## 6: Improvement

1. **Baseline:** the official LSTM (E0) with 5 days of input. Validation loss 0.1287.
2. **Settings:** everything else kept the same: LSTM(32), learning rate 0.001, batch 256, 10 epochs.
3. **Change:** input reduced from 5 days to 2.5 days (`past = 360`).
4. **Why:** for a 12-hour forecast, the current weather and the last day or two matter most. An LSTM finds it harder to use information from far back, so the older data may just get in the way.
5. **Result:** validation loss 0.1205 (6.4 % lower), lower at every epoch, a smaller train–validation gap (0.021 vs 0.028), and half the input per forecast.
6. **Conclusion:** the shorter input gave a better forecast with less data, so it is my final model. The other changes didn't help, so I didn't combine them.

| Baseline (5 days of input) | Final model (2.5 days of input) |
|---|---|
| ![E0](results/lstm/E0_loss_curve.png) | ![E3](results/lstm/E3_loss_curve.png) |

Example forecasts from the final model are below. They are different windows from the baseline's examples (a shorter input moves where the validation windows start), and five examples are too few to judge a model. The validation loss, measured over more than 118,000 windows, is the real comparison.

| | | |
|---|---|---|
| ![](results/lstm/E3_prediction_1.png) | ![](results/lstm/E3_prediction_2.png) | ![](results/lstm/E3_prediction_3.png) |
| ![](results/lstm/E3_prediction_4.png) | ![](results/lstm/E3_prediction_5.png) | |

## 7: Questions (Task 4)

**Which model did you find easier to understand and why?**

The LSTM. It reads the data one hour at a time and keeps a memory, which felt like a filter processing a signal. It's only two layers, so it was easy to follow. The Transformer has many more parts repeated four times, and attention compares every step with every other step at once, which is harder to picture. I really noticed this when I tried to find out why the Transformer only got 51.6 %. I had to go through it layer by layer.

**What improvement did you try, and what did you learn from it?**

I tried a bigger LSTM, two layers, a shorter input and a higher learning rate. The bigger models didn't help, and the higher learning rate made it worse. The shorter input was the only change that helped, lowering the validation loss by 6.4 % with half the input.

I learned that more isn't always better. A bigger model or more history only helps if that's what's holding the model back. Here, the useful information was in the recent past, and the extra history made it harder to find. I also learned that one run can be misleading: E1 almost stopped early after a bumpy start, which would have made it look much worse than it was.

## 8: Findings and limitations

**Findings**

1. The LSTM trained well and didn't overfit. The Transformer didn't learn, because of how it's set up for one-channel data.
2. A shorter input (2.5 days) was the only change that helped: 6.4 % lower validation loss with half the input.
3. A bigger or deeper LSTM didn't help, and a higher learning rate made it worse.

**Limitations**

- Each setting was run only once, so small differences could change if repeated.
- The LSTM runs stopped at 10 epochs while still improving.
- The Transformer was kept as given. Keeping all 500 values after pooling would be the first fix to try.

## References

- Keras: [Timeseries classification with a Transformer model](https://keras.io/examples/timeseries/timeseries_classification_transformer/)
- Keras: [Timeseries forecasting for weather prediction](https://keras.io/examples/timeseries/timeseries_weather_forecasting/)
