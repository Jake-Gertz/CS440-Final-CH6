"""
make_balanced_dataset.py - Step 0: build our balanced dataset from DikeDataset.

NEW FILE (not in the original repo). The book's code expects the binaries to
already be sorted into data/binary/Benign/ and data/binary/Virus/ but does not
provide any data. This script fills those folders from DikeDataset.

What it does:
    1. Reads DikeDataset's label files (labels/benign.csv and labels/malware.csv).
    2. Keeps only Windows PE programs (.exe). DikeDataset also has Office
       documents (OLE files), which are not part of Chapter 6.
    3. Uses ALL benign programs (982) and a RANDOM sample of the same number of
       malware programs (out of 8,970), so the two classes are balanced like the
       book's dataset. A fixed random seed means everyone gets the same sample.
    4. Creates symbolic links (shortcuts) in data/binary/ that point to the real
       files, so nothing is copied and no extra disk space is used.
    5. Writes data/manifest.csv listing every chosen file, its label, and size.

Run it from the code folder:
    python make_balanced_dataset.py

The folder name "Virus" is kept from the original code, where it means
"any malware", not only the virus family.
"""
import os
import pandas as pd
import config

DIKE_ROOT = os.path.expanduser('~/cs440/DikeDataset')
OUT_DIR = 'data/binary'


def load_pe_rows(class_name):
    """Read one DikeDataset label file and keep only the PE (.exe) rows."""
    df = pd.read_csv(os.path.join(DIKE_ROOT, 'labels', class_name + '.csv'))
    df = df[df['type'] == 0].copy()   # type 0 = PE program, type 1 = OLE document
    df['source_path'] = [os.path.join(DIKE_ROOT, 'files', class_name, h + '.exe') for h in df['hash']]
    df = df[df['source_path'].map(os.path.exists)]
    return df


def main():
    benign = load_pe_rows('benign')
    malware = load_pe_rows('malware')
    print('Available PE files: %d benign, %d malware' % (len(benign), len(malware)))

    # Balance the classes: take as many malware files as there are benign files.
    # random_state = config.seed makes the "random" choice repeatable.
    malware = malware.sample(n=len(benign), random_state=config.seed)

    benign['label'] = config.benign_label
    benign['folder'] = 'Benign'
    malware['label'] = config.malware_label
    malware['folder'] = 'Virus'
    chosen = pd.concat([benign, malware], ignore_index=True)

    for folder in ['Benign', 'Virus']:
        os.makedirs(os.path.join(OUT_DIR, folder), exist_ok=True)

    for _, row in chosen.iterrows():
        link_path = os.path.join(OUT_DIR, row['folder'], row['hash'])
        if not os.path.exists(link_path):
            os.symlink(row['source_path'], link_path)

    chosen['size_kb'] = [round(os.path.getsize(p) / 1024, 1) for p in chosen['source_path']]
    chosen[['hash', 'folder', 'label', 'malice', 'size_kb']].to_csv('data/manifest.csv', index=False)
    print('Linked %d benign and %d malware files into %s/' % (
        (chosen['label'] == config.benign_label).sum(),
        (chosen['label'] == config.malware_label).sum(), OUT_DIR))
    print('List of chosen files saved to data/manifest.csv')


if __name__ == '__main__':
    main()
