"""Print the installed pybobyqa and Cobaya BOBYQA interfaces."""
import inspect
import pybobyqa


print("pybobyqa version:", getattr(pybobyqa, "__version__", "unknown"))
print("pybobyqa.solve:", inspect.signature(pybobyqa.solve))
