import csv
from pathlib import Path


__all__ = ['DramBankScaler']

class DramBankScaler:
    """Scale DRAM geometry and energy using dimensionless GDL-256 ratios."""

    def __init__(self, file_path: str = None):
        self.data_area = self._load_bank_geometry()
        self.data_energy = self._load_bank_pim_energy()

    def _load_bank_geometry(self):
        """
        Reads the CSV file and returns a dictionary:
            gdl_num -> (bank_height_ratio, bank_length_ratio)
        Both ratios are normalized to the corresponding GDL-256 measurement.
        """
        data = {}
        current_file = Path(__file__).resolve()
        current_dir = current_file.parent.parent
        file_path = current_dir / 'data' / 'area_table_dram_gdl.csv'

        with open(file_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                gdl = int(row['gdl_num'])
                bank_height = float(row['bank_height_ratio'])
                bank_length = float(row['bank_length_ratio'])
                data[gdl] = (bank_height, bank_length)

        return data

    def _load_bank_pim_energy(self):
        """
        Reads the CSV file and returns a dictionary:
            gdl_num -> mean PIM read/write energy relative to GDL 256

        The stored mean was computed before normalization. Averaging the two
        independently normalized read/write columns would change their weights.
        """
        data = {}
        current_file = Path(__file__).resolve()
        current_dir = current_file.parent.parent
        file_path = current_dir / 'data' / 'energy_table_dram_gdl.csv'

        with open(file_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                gdl = int(row['gdl_num'])
                energy_pim = float(row['pim_mean_per_bit_ratio'])
                data[gdl] = energy_pim

        return data

    def get_bank_scaling_area(
        self,
        org_gdl_num: int,
        target_gdl_num: int,
    ) -> tuple[float, float]:
        """
        Returns:
            (height_ratio, length_ratio)
        where:
            height_ratio = target / original
            length_ratio = target / original
        """

        if org_gdl_num not in self.data_area:
            raise ValueError(f"Original gdl_num {org_gdl_num} not found in data.")
        if target_gdl_num not in self.data_area:
            raise ValueError(f"Target gdl_num {target_gdl_num} not found in data.")

        org_h, org_l = self.data_area[org_gdl_num]
        tgt_h, tgt_l = self.data_area[target_gdl_num]

        height_ratio = tgt_h / org_h
        length_ratio = tgt_l / org_l

        return height_ratio, length_ratio

    def get_bank_scaling_energy(
        self,
        org_gdl_num: int,
        target_gdl_num: int,
    ) -> float:
        """
        Returns:
            ratio: target / original
        """

        if org_gdl_num not in self.data_energy:
            raise ValueError(f"Original gdl_num {org_gdl_num} not found in data.")
        if target_gdl_num not in self.data_energy:
            raise ValueError(f"Target gdl_num {target_gdl_num} not found in data.")

        org_energy = self.data_energy[org_gdl_num]
        tgt_energy = self.data_energy[target_gdl_num]

        ratio = tgt_energy / org_energy

        return ratio

if __name__ == "__main__":
    # Example usage

    org_gdl_num = 256
    target_gdl_num = 1024

    scaler = DramBankScaler()

    energy_ratio = scaler.get_bank_scaling_energy(org_gdl_num, target_gdl_num)
    print(f"Energy Ratio: {energy_ratio:.4f}")
    area_height_ratio, area_length_ratio = scaler.get_bank_scaling_area(org_gdl_num, target_gdl_num)
    print(f"Area Height Ratio: {area_height_ratio:.4f}")
    print(f"Area Length Ratio: {area_length_ratio:.4f}")
