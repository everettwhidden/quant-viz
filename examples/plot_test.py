import matplotlib.pyplot as plt


if __name__ == "__main__":
    bits = [8, 6, 4, 3, 2]

    acc  = [96.52, 96.33, 95.73, 91.48, 6.39]

    plt.plot(bits, acc, marker="o", label= "full model")
    plt.plot(bits, [96.53, 96.48, 96.16, 95.55, 8.85], marker="o", label="fc2 only")
    plt.axhline(96.51, linestyle="--", label="float32")
    plt.xlabel("bits")
    plt.ylabel("accuracy")
    plt.legend()
    plt.savefig("results/test.png")
    plt.close()


