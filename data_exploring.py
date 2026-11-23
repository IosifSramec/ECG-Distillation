import wfdb
import matplotlib.pyplot as plt
from pathlib import Path
rec = wfdb.rdrecord('rec_1', pn_dir='ecgiddb/Person_01')
root=Path('data/ecgiddb')
froot = Path('data/ecgiddb')
people_dict = {}

for person_dir in sorted(root.iterdir()):
    if not person_dir.is_dir():
        continue
    people_dict[person_dir.name] = [
        hea.with_suffix('')                          # data/ecgiddb/Person_01/rec_1 
        for hea in sorted(person_dir.glob('rec_*.hea'))
    ]
print(len(people_dict))
print(min([len(v) for v in people_dict.values()]))
print(max([len(v) for v in people_dict.values()]))
print(len([len(v) for v in people_dict.values() if len(v) > 1]))
plt.hist([len(v) for v in people_dict.values() if len(v) > 1], bins=20)
plt.xlabel('Number of Records')
plt.ylabel('Frequency')
plt.title('Distribution of ECG Records per Person')
plt.show()