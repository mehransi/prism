from torchvision.models import resnet152

from base import batch_coefficients, entry, print_coefficients, vision_trace

MODEL = "resnet152"


def extract():
    model = resnet152(weights=None).eval()
    return [entry(MODEL, batch_coefficients(lambda b: vision_trace(model, b)))]


def main():
    print_coefficients(MODEL, extract()[0])


if __name__ == "__main__":
    main()
