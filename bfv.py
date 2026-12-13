import csv
import tenseal as ts
import time
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path

DATA_FILE = "netflix_customer_churn.csv"
ENCRYPT_FILE = "encrypted_watch_hours_bfv.bin"
RESULTS_FILE = "encrypted_aggregates_bfv.bin"
SECRET_CONTEXT_FILE = "secret_context_bfv.bin"

EXPECTED_ROWS = 5000
CHUNK_SIZE = 2048
CHUNK_COUNT = (EXPECTED_ROWS + CHUNK_SIZE - 1) // CHUNK_SIZE

# BFV stores integers, so watch hours are encoded in thousandths.
SCALE = 1000

# A batching-compatible plaintext modulus for BFV at this polynomial degree.
PLAIN_MODULUS = 532709377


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
        """Encrypt padded fixed-point watch-hour and membership chunks."""
        if len(data) != EXPECTED_ROWS:
            raise ValueError(
                f"Expected {EXPECTED_ROWS} dataset rows, found {len(data)}."
            )
        if not data:
            raise ValueError("No watch_hours values found.")

        values = []
        for row in data:
            try:
                value = Decimal(row["watch_hours"])
            except (InvalidOperation, KeyError) as exc:
                raise ValueError("Invalid or missing watch_hours value.") from exc

            if not value.is_finite() or value < 0:
                raise ValueError(
                    "watch_hours values must be finite and nonnegative."
                )

            scaled_value = int(
                (value * SCALE).to_integral_value(rounding=ROUND_HALF_UP)
            )
            values.append(scaled_value)

        # The aggregate must stay below the modulus to avoid modular wraparound.
        if sum(values) >= PLAIN_MODULUS:
            raise ValueError(
                "Scaled watch-hour total exceeds the BFV plaintext modulus. "
                "Use a larger valid plaintext modulus or a lower SCALE."
            )

        secret_context = ts.context(
            ts.SCHEME_TYPE.BFV,
            poly_modulus_degree=8192,
            plain_modulus=PLAIN_MODULUS,
        )
        secret_context.generate_galois_keys()

        # Store privately; do not send this key file to the analyzer.
        Path(secret).write_bytes(
            secret_context.serialize(save_secret_key=True)
        )

        public_context = secret_context.copy()
        public_context.make_context_public()

        encrypted_blobs = [public_context.serialize()]

        for chunk_start in range(0, len(values), CHUNK_SIZE):
            value_chunk = values[chunk_start : chunk_start + CHUNK_SIZE]
            membership_chunk = [1] * len(value_chunk)

            # Pad each chunk to the same fixed length.
            padding = CHUNK_SIZE - len(value_chunk)
            value_chunk += [0] * padding
            membership_chunk += [0] * padding

            encrypted_values = ts.bfv_vector(secret_context, value_chunk)
            encrypted_membership = ts.bfv_vector(
                secret_context, membership_chunk
            )

            encrypted_blobs.append(encrypted_values.serialize())
            encrypted_blobs.append(encrypted_membership.serialize())

        write_blob_file(outfile, *encrypted_blobs)

    @staticmethod
    def decrypt(infile: str, secret: str) -> float:
        """Decrypt aggregate sum and count, then calculate the average."""
        secret_context = ts.context_from(
            Path(secret).read_bytes()
        )
        encrypted_sum_bytes, encrypted_count_bytes = read_blob_file(
            infile, expected_blobs=2
        )

        encrypted_sum = ts.bfv_vector_from(
            secret_context, encrypted_sum_bytes
        )
        encrypted_count = ts.bfv_vector_from(
            secret_context, encrypted_count_bytes
        )

        total = encrypted_sum.decrypt()[0]
        count = encrypted_count.decrypt()[0]

        if count <= 0:
            raise ValueError("Decrypted count is zero or invalid.")

        return float(total / count / SCALE)


class Analyzer:
    @staticmethod
    def analyze(infile: str, outfile: str) -> None:
        """Sum encrypted chunks without decrypting them."""
        expected_input_blobs = 1 + (2 * CHUNK_COUNT)
        blobs = read_blob_file(infile, expected_blobs=expected_input_blobs)
        public_context = ts.context_from(blobs[0])

        encrypted_sum = None
        encrypted_count = None

        for chunk_index in range(CHUNK_COUNT):
            values_bytes = blobs[1 + (2 * chunk_index)]
            membership_bytes = blobs[2 + (2 * chunk_index)]

            encrypted_values = ts.bfv_vector_from(
                public_context, values_bytes
            )
            encrypted_membership = ts.bfv_vector_from(
                public_context, membership_bytes
            )

            chunk_sum = encrypted_values.sum()
            chunk_count = encrypted_membership.sum()

            if encrypted_sum is None:
                encrypted_sum = chunk_sum
                encrypted_count = chunk_count
            else:
                encrypted_sum += chunk_sum
                encrypted_count += chunk_count

        if encrypted_sum is None or encrypted_count is None:
            raise ValueError("No encrypted chunks found.")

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
