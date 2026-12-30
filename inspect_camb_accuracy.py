import camb

params = camb.CAMBparams()
print(params.Accuracy)
for name in dir(params.Accuracy):
    if "Boost" in name or "Accuracy" in name or "Kmax" in name:
        print(name, getattr(params.Accuracy, name))
