from torchvision.models import mobilenet_v3_small

from base import batch_coefficients, entry, print_coefficients, vision_trace

MODEL = "mobilenet_v3_small"


def extract():
    model = mobilenet_v3_small(weights=None).eval()
    return [entry(MODEL, batch_coefficients(lambda b: vision_trace(model, b)))]


def main():
    print_coefficients(MODEL, extract()[0])


if __name__ == "__main__":
    main()
