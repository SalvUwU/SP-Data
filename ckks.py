import csv
import tenseal as ts
import time
from pathlib import Path

DATA_FILE = "netflix_customer_churn.csv"
ENCRYPT_FILE = "encrypted_watch_hours.bin"
RESULTS_FILE = "encrypted_aggregates.bin"
SECRET_CONTEXT_FILE = "secret_context.bin"

# Public, fixed batch capacity. (in this case, we're using 1st power of 2 > 5000)
CAPACITY = 1 << 13


def write_blob_file(path: str, *blobs: bytes) -> None:
    """Write length-prefixed byte strings."""
    with open(path, "wb") as f:
        for blob in blobs:
            f.write(len(blob).to_bytes(8, "big"))
            f.write(blob)


def read_blob_file(path: str, expected_blobs: int) -> list[bytes]:
    """Read a file containing length-prefixed byte strings."""
    raw = Path(path).read_bytes()
    blobs = []
    offset = 0

    for _ in range(expected_blobs):
        if offset + 8 > len(raw):
            raise ValueError("Invalid file: missing blob length.")
        length = int.from_bytes(raw[offset : offset + 8], "big")
        offset += 8

        end = offset + length
        if end > len(raw):
            raise ValueError("Invalid file: truncated blob.")
        blobs.append(raw[offset:end])
        offset = end

    if offset != len(raw):
        raise ValueError("Invalid file: unexpected trailing data.")

    return blobs


class Holder:
    @staticmethod
    def encrypt(data, outfile: str, secret: str) -> None:
        """Encrypt padded watch-hour and membership vectors."""
        if len(data) > CAPACITY:
            raise ValueError(f"Dataset exceeds fixed capacity of {CAPACITY}.")
        if not data:
            raise ValueError("No watch_hours values found.")

        values = [float(row["watch_hours"]) for row in data]
        membership = [1.0] * len(values)

        # Pad both vectors to the same fixed length.
        values += [0.0] * (CAPACITY - len(values))
        membership += [0.0] * (CAPACITY - len(membership))

        secret_context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=8192,
            coeff_mod_bit_sizes=[60, 40, 40, 60],
        )
        secret_context.global_scale = 2**40
        secret_context.generate_galois_keys()

        # Store privately; do not send this key file to the analyzer.
        Path(secret).write_bytes(
            secret_context.serialize(save_secret_key=True)
        )

        public_context = secret_context.copy()
        public_context.make_context_public()

        encrypted_values = ts.ckks_vector(secret_context, values)
        encrypted_membership = ts.ckks_vector(secret_context, membership)

        write_blob_file(
            outfile,
            public_context.serialize(),
            encrypted_values.serialize(),
            encrypted_membership.serialize(),
        )

    @staticmethod
    def decrypt(infile: str, secret: str) -> float:
        """Decrypt aggregate sum and count, then calculate the average."""
        secret_context = ts.context_from(
            Path(secret).read_bytes()
        )
        encrypted_sum_bytes, encrypted_count_bytes = read_blob_file(
            infile, expected_blobs=2
        )

        encrypted_sum = ts.ckks_vector_from(
            secret_context, encrypted_sum_bytes
        )
        encrypted_count = ts.ckks_vector_from(
            secret_context, encrypted_count_bytes
        )

        total = encrypted_sum.decrypt()[0]
        count = encrypted_count.decrypt()[0]

        if count <= 0:
            raise ValueError("Decrypted count is zero or invalid.")

        return float(total / count)


class Analyzer:
    @staticmethod
    def analyze(infile: str, outfile: str) -> None:
        """Sum both encrypted vectors without decrypting them."""
        context_bytes, values_bytes, membership_bytes = read_blob_file(
            infile, expected_blobs=3
        )
        public_context = ts.context_from(context_bytes)

        encrypted_values = ts.ckks_vector_from(
            public_context, values_bytes
        )
        encrypted_membership = ts.ckks_vector_from(
            public_context, membership_bytes
        )

        encrypted_sum = encrypted_values.sum()
        encrypted_count = encrypted_membership.sum()

        write_blob_file(
            outfile,
            encrypted_sum.serialize(),
            encrypted_count.serialize(),
        )


if __name__ == "__main__":
    with open(DATA_FILE, newline="", encoding="utf-8") as f:
        data = list(csv.DictReader(f))

    s = time.time()
    Holder.encrypt(data, ENCRYPT_FILE, SECRET_CONTEXT_FILE)
    print("Holder Encryption:", (time.time() - s) * 1e3, "ms")

    s = time.time()
    Analyzer.analyze(ENCRYPT_FILE, RESULTS_FILE)
    print("Analyzer Calculations:", (time.time() - s) * 1e3, "ms")

    s = time.time()
    avg = Holder.decrypt(RESULTS_FILE, SECRET_CONTEXT_FILE)
    print("Holder Decryption:", (time.time() - s) * 1e3, "ms")

    print(f"Average watch_hours: {avg:.4f}")
