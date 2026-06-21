## Final Result and Methodological Explanation

### Dataset Context

This project uses the **Environmental Sensor Telemetry Data** dataset from Kaggle. The dataset contains real IoT telemetry readings collected from multiple connected environmental sensor devices. The raw data include timestamped sensor measurements such as temperature, humidity, carbon monoxide, LPG, smoke, light status, and motion status.

The dataset is loaded in the Kaggle notebook from the following path:

```text
/kaggle/input/datasets/garystafford/environmental-sensor-data-132k/iot_telemetry_data.csv
```

### Industrial Context

The selected dataset represents a practical **industrial IoT environmental monitoring scenario**. Similar sensor systems are used in smart buildings, laboratories, storage facilities, manufacturing environments, server rooms, and safety-sensitive indoor spaces. In these environments, continuous monitoring of temperature, humidity, gas levels, smoke, light, and motion helps detect abnormal conditions, support ventilation decisions, protect equipment, and improve operational safety.

Predicting future environmental sensor trends is useful because it allows a system to respond before a risky or undesirable condition becomes severe.

### Prediction Target and Target Variable

The main prediction target is **temperature 15 minutes ahead**.

Instead of directly predicting the future temperature as an isolated value, the final model predicts the **15-minute-ahead temperature change** relative to the current reading. The final predicted temperature is then calculated by adding the predicted temperature change to the current temperature.

```text
Predicted future temperature = Current temperature + Predicted temperature change
```

This residual forecasting approach is logical because short-term temperature prediction is strongly influenced by the current temperature. Therefore, the machine learning model focuses on learning the additional change beyond the simple persistence baseline.

### Data Cleaning Justification

Real IoT sensor data often contain practical quality problems such as duplicate transmissions, irregular timestamps, temporary communication dropouts, hardware noise, and physically unrealistic readings. Because of this, the notebook applies a structured cleaning pipeline before modeling.

The cleaning process includes timestamp conversion, sorting by device and time, duplicate removal, device-level resampling to a consistent one-minute time grid, physical validity checks, and short-gap handling. Resampling is important because time-series models require consistent time intervals. Physical checks are used to identify suspicious or impossible values, while short-gap handling helps reduce the effect of temporary sensor dropouts without creating unrealistic long sections of artificial data.

Aggressive spike removal was avoided unless values were clearly invalid, because sudden changes in environmental sensors may sometimes represent real events rather than errors. This keeps the pipeline realistic and prevents over-cleaning of meaningful sensor behavior.

### Feature Engineering Justification

The notebook uses time-series feature engineering to convert raw sensor readings into meaningful predictive inputs. Lag features are used because recent sensor readings are usually the strongest predictors of near-future readings. Rolling-window features are used to summarize local trends and smooth short-term hardware noise. Rolling standard deviation features help represent instability or fluctuation in sensor behavior.

The feature engineering process includes:

* Lagged sensor readings from previous time steps
* Rolling mean features to capture recent trends
* Rolling standard deviation features to capture local variability
* Temperature difference and slope features to capture rate of change
* Cyclical time features to represent daily time patterns
* Device identity features to account for device-specific behavior

These features allow the model to learn both short-term sensor memory and broader environmental movement patterns.

### Model Choice

The final model is a **residual ExtraTrees regression model**. This model was selected because, after feature engineering, the task becomes a structured tabular time-series regression problem. ExtraTrees is suitable for this type of data because it can model nonlinear relationships, handle interactions among sensor variables, and remain robust to noisy inputs.

A deep learning model was not selected as the main model because the dataset covers only a short monitoring period from a small number of devices. In this situation, a well-designed tree-based model is more reliable, easier to interpret, and less likely to overfit than a larger sequence neural network.

### Overfitting Protection

The notebook guards against overfitting and time-series leakage in several ways. First, it uses a chronological train-validation-test split instead of random splitting. This ensures that the model is trained on earlier data and evaluated on future unseen data, which better reflects a real forecasting situation.

Second, lag and rolling-window features are created carefully so that future information is not used to predict past or current values. Third, model selection is based on validation performance before final testing. Finally, the model is compared against a strong persistence baseline to confirm that it learns useful predictive patterns rather than simply benefiting from the natural smoothness of temperature data.

### Final Model Performance

On the untouched future test period, the model achieved:

| Model                |      MAE |     RMSE |       R² |      MAPE |
| -------------------- | -------: | -------: | -------: | --------: |
| Persistence Baseline | 0.199307 | 0.344064 | 0.991857 | 0.863548% |
| Residual ExtraTrees  | 0.152097 | 0.267813 | 0.995066 | 0.670019% |

The final residual ExtraTrees model reduced MAE by approximately **23.7%** and RMSE by approximately **22.2%** compared with the persistence baseline.

This improvement shows that the model learned useful short-term temperature trend patterns beyond simply assuming that the future temperature will remain the same as the current reading.
