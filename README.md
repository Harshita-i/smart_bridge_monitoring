# Smart Bridge Monitoring

A monitoring system for the Vänersborg Bridge in Sweden. It finds unusual sensor behaviour, decides whether the cause looks like a **cyberattack**, **structural damage** or **normal bridge activity**, and takes attacked sensors out of service without hiding real damage.


## How it works

```
24 sensors, 200 samples per second
        |
        v
1-second windows (200 x 24)
        |
        +--> Sensor health checks (frozen or copied data)
        |
        v
LSTM autoencoder: is this window unusual?
        |
        v
Random Forest: physical, attack or damage?
        |
        v
Safety rules: quarantine the sensor, alert an engineer, or keep watching
```

**Main principle:** an unusual reading is treated as possibly real unless there is proof of an attack. The classifier's opinion alone never quarantines a sensor.

## Project status

| Part | Status |
|---|---|
| Objective 1: Data gathering and cleaning | Done |
| Objective 2: Anomaly detection with an LSTM autoencoder | Done |
| Objective 3: attack vs damage vs normal | Done |
| Objective 4: sensor quarantine, alerts and safety rules | Done |
| Digital twin dashboard | Planned |
| Edge deployment and secure communication | Planned |

The system currently replays recorded data. It is not connected to a live bridge.

## Dataset

Vänersborg Bridge dataset, [Zenodo record 8300495](https://zenodo.org/records/8300495). It includes recordings from before, during and after a real fracture in March 2023.

| Split | Recordings | Windows |
|---|---|---|
| Training (healthy) | 45 | 34,134 |
| Validation (healthy) | 12 | 6,813 |
| Fracture | 1 | 1,102 |
| Post-fracture | 6 | 4,998 |

The 24 channels are 15 strain gauges (SG1-SG11, SG13-SG16), 5 accelerometers (A1-A5), an inclinometer, wind direction, wind speed and air temperature.

The dataset contains no cyberattacks and only one real fracture, so attacks and additional damage events are simulated on healthy recordings. For Objectives 3 and 4, the validation recordings are divided into 8 for development and 4 held out for testing.

## Setup

Python 3.11 or newer is recommended.

```bash
git clone https://github.com/Harshita-i/smart_bridge_monitoring.git
cd smart_bridge_monitoring
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`.

If the saved models do not load, install the versions they were last used with:

```bash
pip install scikit-learn==1.9.1 tensorflow==2.21.0 keras==3.14.0 joblib==1.6.0
```

## Simulated attacks

| Group | Types |
|---|---|
| False values | `spike`, `repeated_spikes`, `bias`, `long_bias`, `drift`, `slow_drift`, `noise_injection` |
| Old or stuck data | `replay`, `noisy_replay`, `freeze`, `delay` |
| Several sensors | `coordinated_bias`, `coordinated_replay`, `mass_attack` |
| Copy of the real crack | `fake_damage` |

## Decisions and alerts

| Name | Meaning |
|---|---|
| `NORMAL` | Nothing unusual |
| `ANOMALY_WATCH` | Unusual window, no action needed yet |
| `SUSPECTED_ATTACK` | Evidence of an attack, not yet repeated enough to quarantine |
| `UNCONFIRMED_ATTACK` | Looks like an attack but there is no proof; an engineer should check |
| `QUARANTINE` | Sensor removed from use; its readings are estimated from the other sensors |
| `POSSIBLE_DAMAGE` | Possible structural damage; inspect the bridge |
| `EXTREME_EVENT` | Reading far outside the healthy range; inspect the bridge |
| `SUDDEN_JUMP` | A strain gauge changed abruptly and stayed there |
| `ENGINEER_REVIEW` | Suspicious sensor in an area already waiting for inspection |
| `CYBER_INCIDENT` | Many sensors attacked at once; do not trust the live data |
| `COVERAGE` | The number of working sensors became too low, or recovered |
| `SPIKE_CLEANED` | A physically impossible spike was removed and logged |
| `REMINDER` | An earlier alert is still open |

### Safety rules

- **Proof before quarantine:** a sensor must be frozen, send copied data, act alone while all its neighbours are quiet, or show repeated impossible spikes.
- **Damage comes first:** when nearby sensors of another type also react, the system raises a damage alert instead of a quarantine.
- **Engineer hold:** after a damage alert, the area stays on hold until an engineer clears it. Only frozen or copied data can still cause a quarantine there.
- **Coverage guard:** monitoring is reported as `OK`, `DEGRADED` or `BLIND`, depending on how many sensors are healthy.
- **Engineer release:** a quarantined sensor returns to service only when an engineer releases it.

## Results

Full system on the 4 held-out recordings, using simulated attacks and damage:

| Measure | Result |
|---|---|
| Attacks handled (quarantined, cleaned or sent to an engineer) | 80.4% |
| Attacks quarantined | 50.0% |
| Median time to quarantine | 1.2 s |
| Healthy sensors wrongly quarantined | 1 |
| Simulated damage events that raised an engineer alert | 100% (24 of 24) |
| Damage events followed by a quarantine | 12.5% (3 of 24) |
| Quarantines on post-fracture recordings without attacks | 0 |
| Processing time per 1-second window | about 17 ms |

These results were measured before the sudden-jump check was added. That check has only been tested on the development recordings.

The final classifier reached 87.1% accuracy and a macro F1 score of 0.81 on flagged windows, in cross-validation grouped by recording.

In the replay of the real fracture, the system raised `POSSIBLE_DAMAGE` and `EXTREME_EVENT` alerts and did not quarantine A5, the accelerometer that reacted most strongly.

## Main files

| File | Purpose |
|---|---|
| `src/config.py` | Shared paths and the list of held-out recordings |
| `src/preprocess.py`, `src/fit_scaler.py`, `src/transform_data.py`, `src/create_seq.py` | Clean, scale and split the data into windows |
| `src/train_lstm.py`, `src/calculate_threshold.py` | Train the autoencoder and set the anomaly threshold |
| `src/attack_simulator.py`, `src/damage_simulator.py` | Create labelled attacks and damage |
| `src/features.py`, `src/build_features.py`, `src/dataset_v2.py` | Turn windows into classifier features |
| `src/classifier_v2.py` | Final classifier: physical, attack or damage |
| `src/sensor_health.py` | Detect frozen and copied sensor data |
| `src/quarantine.py` | Main monitoring system: decisions, quarantine and alerts |
| `src/evaluate_system.py` | Evaluate the full system |

`src/classifier.py`, `src/evaluate_quarantine.py`, `src/evaluate_noisy_replay.py` and `src/damage_experiment.py` belong to earlier experiments. The `analyse_*`, `inspect_*`, `check_*` and `plot*` scripts are for exploring the data and results.
