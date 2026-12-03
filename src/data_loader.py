"""Load the raw listings data, from S3 (default) or from the local copy."""
import pandas as pd

import config
from s3_utils import read_csv_from_s3


def load_raw_data(source: str = "s3") -> tuple[pd.DataFrame, str]:
    """Return (dataframe, source_uri)."""
    if source == "s3":
        uri = f"s3://{config.S3_BUCKET}/{config.S3_RAW_KEY}"
        print(f"Reading raw data from {uri} ...")
        df = read_csv_from_s3(config.S3_BUCKET, config.S3_RAW_KEY, config.AWS_REGION)
    elif source == "local":
        uri = str(config.LOCAL_RAW_PATH)
        print(f"Reading raw data from local file {uri} ...")
        df = pd.read_csv(config.LOCAL_RAW_PATH)
    else:
        raise ValueError(f"Unknown source: {source!r} (use 's3' or 'local')")
    print(f"Loaded {len(df):,} rows x {df.shape[1]} columns")
    return df, uri
