from __future__ import annotations
import os
import numpy as np
from pipeline_config import GlobalConfig


CATALOG_NAME = "0.000_FoF_b0.20_1.bin"
CATALOG_HEADER_DTYPE = np.dtype([
    ("nhalo_tot", "<i4"),
    ("nhalo", "<i4"),
    ("ninfo", "<i4"),
    ("blink", "<f4"),
])
MIN_REQUIRED_NINFO = 98


def read_catalog_path(file_path: str):
    """Read one catalog after validating its declared schema and exact length."""
    if not os.path.exists(file_path):
        return None

    actual_bytes = os.path.getsize(file_path)
    with open(file_path, "rb") as stream:
        header_array = np.fromfile(stream, dtype=CATALOG_HEADER_DTYPE, count=1)
        if len(header_array) != 1:
            raise ValueError(f"catalog header is missing or truncated: {file_path}")

        header = header_array[0]
        nhalo_tot = int(header["nhalo_tot"])
        nhalo = int(header["nhalo"])
        ninfo = int(header["ninfo"])
        if nhalo < 0 or nhalo_tot < nhalo:
            raise ValueError(
                f"invalid halo counts in {file_path}: "
                f"nhalo_tot={nhalo_tot}, nhalo={nhalo}"
            )
        if ninfo < MIN_REQUIRED_NINFO:
            raise ValueError(
                f"catalog ninfo={ninfo} is smaller than the required "
                f"{MIN_REQUIRED_NINFO}: {file_path}"
            )

        expected_bytes = (
            CATALOG_HEADER_DTYPE.itemsize
            + nhalo * ninfo * np.dtype("<f4").itemsize
        )
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"catalog file length mismatch for {file_path}: "
                f"actual={actual_bytes}, expected={expected_bytes}"
            )

        if nhalo == 0:
            return None

        values = np.fromfile(stream, dtype="<f4", count=nhalo * ninfo)
        if values.size != nhalo * ninfo:
            raise ValueError(
                f"catalog payload is truncated for {file_path}: "
                f"actual_values={values.size}, expected_values={nhalo * ninfo}"
            )
        data = values.reshape(nhalo, ninfo)

    data.flags.writeable = False
    return data

class CatalogData:
    """
    Adapter pattern to explicitly map Fortran binary columns to physical meanings.
    Provides backward-compatible slicing via __getitem__.
    """
    def __init__(self, raw_data: np.ndarray):
        self.raw = raw_data
        
    def __len__(self):
        return len(self.raw)
        
    def __getitem__(self, key):
        result = self.raw[key]
        if isinstance(result, np.ndarray) and result.ndim == 2 and result.shape[1] == self.raw.shape[1]:
            return CatalogData(result)
        return result
        
    @property
    def shape(self):
        return self.raw.shape

    @property
    def particles(self):
        return self.raw[:, 0]
        
    @property
    def positions(self):
        """Eulerian positions."""
        return self.raw[:, 1:4]
        
    @property
    def pos_lagrangian(self):
        """Lagrangian positions."""
        return self.raw[:, 7:10]

    @property
    def xx_flat(self):
        """
        Eulerian second-moment tensor, SUMMED over member particles, in
        box-normalized coordinates (position/box length, dimensionless).

        Verified against the binary data: trace(xx) scales as Np^(5/3) and
        trace(xx)/(3*Np) * L_box^2 matches (R_vir^2)/5 to within the expected
        FoF scatter, so the particle-averaged variance is xx / Np.

        Absolute-size conversion: an eigenvalue lambda of this matrix maps to
        a principal RMS length of L_box * sqrt(lambda / Np) in Mpc/h.
        """
        return self.raw[:, 34:43]

    @property
    def qq_flat(self):
        """
        Lagrangian second-moment tensor, AVERAGED over member particles, in
        box-normalized coordinates (position/box length, dimensionless).

        Verified against the binary data: trace(qq)/3 * L_box^2 matches the
        Lagrangian patch variance (R_lag^2)/5 without any extra Np factor.
        Note the normalization differs from xx by a factor of Np; axis ratios
        and eigenvectors are unaffected, absolute sizes are not.

        Absolute-size conversion: an eigenvalue lambda of this matrix maps to
        a principal RMS length of L_box * sqrt(lambda) in Mpc/h (no Np factor).
        """
        return self.raw[:, 43:52]

    @property
    def lambda_tide_catalog(self):
        """
        Physical tidal eigenvalues in DESCENDING order (positive = collapsing
        axis). The stored tide matrix has the opposite sign:
        tide = -sum_k lambda_k v_k v_k^T (verified to ~1e-7 relative error),
        so use these values directly rather than eigvalsh(tide).
        """
        return self.raw[:, 82:85]


def read_catalog_data(fi: int, config: GlobalConfig) -> CatalogData | None:
    """
    공통 I/O: 파일을 읽고 파싱하여 물리 의미가 부여된 어댑터(CatalogData)를 반환.
    """
    file_path = os.path.join(config.dir_path + str(fi), CATALOG_NAME)
    raw_data = read_catalog_path(file_path)
    if raw_data is None:
        return None
    return CatalogData(raw_data)
