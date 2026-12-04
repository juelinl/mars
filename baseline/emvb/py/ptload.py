"""torch.load for plain tensors without torch: reads PLAID's .pt files in an environment without torch."""
import pickle, zipfile
import numpy as np

DT = {"FloatStorage": np.float32, "HalfStorage": np.float16, "IntStorage": np.int32, "LongStorage": np.int64,
      "ByteStorage": np.uint8, "CharStorage": np.int8, "ShortStorage": np.int16, "DoubleStorage": np.float64,
      "BoolStorage": np.bool_, "BFloat16Storage": None}


def load_pt(path):
    """torch.load for plain tensors (and tuples/lists/dicts of them) without torch."""
    z = zipfile.ZipFile(path)
    prefix = z.namelist()[0].split("/")[0]
    storages = {}

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod == "torch._utils" and name == "_rebuild_tensor_v2":
                def rebuild(storage, offset, size, stride, *rest):
                    if not size:
                        return storage[offset:offset + 1].reshape(())
                    item = storage.itemsize
                    return np.lib.stride_tricks.as_strided(storage[offset:], shape=tuple(size),
                                                           strides=tuple(s * item for s in stride)).copy()
                return rebuild
            if mod == "torch" and name.endswith("Storage"):
                return name
            if mod == "collections" and name == "OrderedDict":
                import collections
                return collections.OrderedDict
            return super().find_class(mod, name)

        def persistent_load(self, pid):
            _, cls, key, _, numel = pid
            if key not in storages:
                dt = DT[cls if isinstance(cls, str) else cls.__name__]
                storages[key] = np.frombuffer(z.read(f"{prefix}/data/{key}"), dtype=dt)
            return storages[key]

    return U(z.open(f"{prefix}/data.pkl")).load()
