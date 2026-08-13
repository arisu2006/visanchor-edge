import pandas as pd
import wfdb
import matplotlib.pyplot as plt

# Load the metadata CSV
df = pd.read_csv('data/ptbxl_database.csv', index_col='ecg_id')
print(df.head())

# Load one sample ECG waveform (record 00001)
signal, fields = wfdb.rdsamp('data/00001_lr')
print('Signal shape:', signal.shape)
print('Fields:', fields)

# Plot Lead I of the waveform to visually confirm it's real ECG data
plt.plot(signal[:, 0])
plt.title('Sample ECG - Lead I')
plt.savefig('sample_ecg.png')
print('Saved sample_ecg.png')