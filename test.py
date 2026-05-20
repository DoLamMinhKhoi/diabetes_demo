import wfdb
import matplotlib.pyplot as plt

# ==========================================
# FILE PATH (without .hea extension)
# ==========================================

record_path = (
    "ecg-diabetes/data/"
    "a-large-scale-12-lead-electrocardiogram-database-for-arrhythmia-study-1.0.0/"
    "WFDBRecords/01/010/JS00001"
)

# ==========================================
# READ RECORD
# ==========================================

record = wfdb.rdrecord(record_path)

# ==========================================
# BASIC INFO
# ==========================================

print("Sampling frequency:", record.fs)
print("Signal shape:", record.p_signal.shape)
print("Lead names:", record.sig_name)

print("\nComments:")
for c in record.comments:
    print(c)

# ==========================================
# PLOT ECG
# ==========================================

plt.figure(figsize=(18, 12))

samples = record.p_signal.shape[0]

for i in range(12):

    plt.subplot(12, 1, i + 1)

    plt.plot(record.p_signal[:samples, i])

    plt.ylabel(record.sig_name[i])

    if i < 11:
        plt.xticks([])

plt.xlabel("Samples")
plt.tight_layout()

plt.savefig("ecg_plot.png")
print("Saved ECG plot to ecg_plot.png")