import argparse

from src import metrics
from src.codec import registry
from src.codec.codec import Codec
from src.codec.codec_config import CodecConfig
from src.codec.wav_io import read_wav, write_wav


def _param(text: str) -> tuple[str, int | float]:
    name, _, value = text.partition("=")
    if not name or not value:
        raise argparse.ArgumentTypeError(f"expected NAME=VALUE, got '{text}'")
    number = float(value)
    return name, int(number) if number.is_integer() and "." not in value else number


def main() -> None:
    parser = argparse.ArgumentParser(description="SCT codec")
    commands = parser.add_subparsers(dest="command", required=True)

    encode = commands.add_parser("encode", help="WAV (16-bit PCM, downmixed to mono) to .sctc")
    encode.add_argument("input")
    encode.add_argument("output")
    rate = encode.add_mutually_exclusive_group()
    rate.add_argument("--bitrate", type=float, help="target bitrate in bit/s (default 64000)")
    rate.add_argument("--gain", type=float, help="fixed global gain; quantiser step is 2^(gain/4)")
    encode.add_argument("--algorithm", default="mdct", choices=sorted(registry.ALGORITHMS))
    encode.add_argument("--n", type=int, default=1024, help="hop size N (frame length 2N)")
    encode.add_argument("--m", type=int, help="coefficients kept per frame (sct and mdct_top_m)")
    encode.add_argument(
        "--param", type=_param, action="append", default=[], metavar="NAME=VALUE",
        help="other algorithm parameters, e.g. --param buckets=128 --param rounds=9",
    )

    decode = commands.add_parser("decode", help=".sctc to WAV")
    decode.add_argument("input")
    decode.add_argument("output")

    args = parser.parse_args()
    if args.command == "encode":
        samples, sample_rate = read_wav(args.input)
        params = dict(args.param)
        if args.m is not None:
            params["m"] = args.m
        config = CodecConfig(algorithm=args.algorithm, n=args.n, algorithm_params=params)
        try:
            codec = Codec(config)
        except ValueError as error:
            parser.error(str(error))
        if args.gain is not None:
            data = codec.encode(samples, sample_rate, global_gain=args.gain)
        else:
            data = codec.encode(samples, sample_rate, target_bitrate=args.bitrate or 64000.0)
        with open(args.output, "wb") as file:
            file.write(data)
        print(f"{len(data)} bytes, {metrics.bitrate(data, len(samples), sample_rate) / 1000:.2f} kbit/s")
    else:
        with open(args.input, "rb") as file:
            samples, sample_rate = Codec.decode(file.read())
        write_wav(args.output, samples, sample_rate)


if __name__ == "__main__":
    main()
