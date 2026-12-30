import cobaya
from cobaya.samplers.minimize.minimize import Minimize

print(cobaya.__file__)
print("default config:", getattr(Minimize, "get_desc", lambda: "")())
