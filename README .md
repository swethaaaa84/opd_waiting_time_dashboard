# OPD Waiting-Time Dashboard
**Live app:**
https://opdwaitingtimedashboard-f7esrx7jr9lopqnza9sz68.streamlit.app/

A dashboard that estimates patient waiting time in a hospital Outpatient Department (OPD) and compares staffing changes, using **synthetic data**.

## Features
- Average wait by hour, with crowding alerts above 20 minutes
- Waiting-time prediction using a Random Forest model
- Model compared with an hourly-average baseline
- Staffing scenario comparison and a "try your own plan" simulator
- AI-generated staffing recommendation (needs a Groq API key)
- Human approval or rejection, saved in SQLite, with decision history

## Results (synthetic data)
| Measure | Result |
|---|---|
| Random Forest average error (MAE) | 3.15 min |
| Hourly-average baseline error (MAE) | 15.14 min |
| Current average wait | 19.6 min |
| Simulated wait with 1 extra morning staff | 6.8 min |

## How to run
```
pip install -r requirements.txt
streamlit run app.py
```
The app reads `opd_data.csv`. To recreate the data, run `python generate_data.py`.

## Tools
Python, pandas, NumPy, scikit-learn, Altair, Streamlit, SQLite, Groq API

## Disclaimers
- **Synthetic data:** No real patient or hospital data is used. The results do not show the performance of any real hospital.
- **Not medical advice:** This tool must not be used for diagnosis, triage or deciding which patient is seen first.
- **Decision support only:** A qualified person must review any staffing change before acting on it.
- **AI output:** The recommendation may be incomplete or wrong. Check its figures against the dashboard.
- **Estimates:** Predicted and simulated waits are not guarantees.
- **External service:** Summary results are sent to Groq to generate the recommendation. Do not add identifiable patient data.
- **API keys:** Never commit your key to the repository.
- **Academic purpose:** This is a demonstration project, not a certified or production system.

## Delimitations (chosen scope)
- One OPD with a single queue
- Arrival hours from 9 AM to 4 PM
- Staffing compared across morning (before 1 PM) and afternoon shifts, based on 4 and 3 staff
- Scenarios reuse the same patients and consultation times, changing only staffing
- Patients are served first come, first served
- Emergencies and medical priority are excluded
- Staff cost is not calculated
- The AI recommends only; it does not change any staffing

## Limitations
- The model is tested only on the latest 20% of the synthetic days.
- The single-patient prediction assumes a Monday, arrival at half past the hour and all available staff busy.
- Saved decisions may be lost when a hosted app restarts, and visitors to a hosted app share the same history.
- The recommendation depends on internet access and the Groq service.

## Future work
- SimPy-based queue simulation
- More departments and priority levels
- Staff cost analysis
- Validation with real data, only with proper permission and anonymisation
