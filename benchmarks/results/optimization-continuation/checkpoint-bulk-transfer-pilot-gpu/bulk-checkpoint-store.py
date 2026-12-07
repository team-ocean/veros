class BulkCheckpointStore:
    """Exact PyTree checkpoints in host RAM or temporary NumPy archives.

    Use as a context manager. Array-only archives occupy an owned subdirectory
    of ``directory`` and are removed on exit. Tree structure stays in the process.
    """

    def __init__(self, template, *, ram_checkpoints, directory=None, disk_checkpoints=None, max_ram_bytes=None):
        import jax
        import numpy as np
        self.ram_checkpoints = _integer(ram_checkpoints, 'ram_checkpoints')
        self.disk_checkpoints = None if disk_checkpoints is None else _integer(disk_checkpoints, 'disk_checkpoints')
        self.directory = directory
        self.max_ram_bytes = None if max_ram_bytes is None else _integer(max_ram_bytes, 'max_ram_bytes')
        leaves, self._structure = jax.tree.flatten(template)
        if any((getattr(leaf, 'weak_type', False) for leaf in leaves)):
            raise TypeError('Checkpoint leaves must have explicit dtypes, as in a packed Veros carry')
        self._schema = [(tuple(leaf.shape), np.dtype(leaf.dtype)) for leaf in leaves]
        self.state_bytes = sum((math.prod(shape) * dtype.itemsize for shape, dtype in self._schema))
        if any((dtype.hasobject or dtype.fields for _, dtype in self._schema)):
            raise TypeError('Checkpoints require numeric array leaves')
        self._checkpoints = {}
        self._temporary = None
        self._active = False
        self._ram_bytes = self._disk_bytes = 0
        self._counts = dict(ram=0, disk=0)
        self.statistics = dict(ram_saves=0, disk_saves=0, ram_restores=0, disk_restores=0, disk_bytes_written=0, disk_bytes_read=0, peak_ram_checkpoints=0, peak_disk_checkpoints=0, peak_ram_bytes=0, peak_disk_bytes=0)

    def __enter__(self):
        if self._active:
            raise RuntimeError('Checkpoint store is already open')
        self._active = True
        return self

    def __exit__(self, *args):
        self._checkpoints.clear()
        self._ram_bytes = self._disk_bytes = 0
        self._counts = dict(ram=0, disk=0)
        self._active = False
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None

    def _require_open(self):
        if not self._active:
            raise RuntimeError('Use CheckpointStore as a context manager')

    def save(self, index, carry, *, storage):
        """Save an independent, lossless copy of every carry leaf."""
        import jax
        import numpy as np
        self._require_open()
        index = _integer(index, 'checkpoint index')
        if index in self._checkpoints:
            raise ValueError(f'Checkpoint {index} already exists')
        leaves, structure = jax.tree.flatten(carry)
        schema = [(tuple(leaf.shape), np.dtype(leaf.dtype)) for leaf in leaves]
        if structure != self._structure or schema != self._schema:
            raise ValueError('Checkpoint tree, shapes, or dtypes differ from the template')
        if storage == 'ram':
            if self._counts['ram'] >= self.ram_checkpoints:
                raise ValueError('RAM checkpoint budget exceeded')
            if self.max_ram_bytes is not None and self._ram_bytes + self.state_bytes > self.max_ram_bytes:
                raise ValueError('RAM checkpoint byte budget exceeded')
            data = [np.array(leaf, copy=True) for leaf in jax.device_get(leaves)]
            size = sum((leaf.nbytes for leaf in data))
            self._ram_bytes += size
        elif storage == 'disk':
            if self.directory is None:
                raise ValueError('Disk checkpoints require a directory')
            if self.disk_checkpoints is not None and self._counts['disk'] >= self.disk_checkpoints:
                raise ValueError('Disk checkpoint budget exceeded')
            if self._temporary is None:
                self._temporary = tempfile.TemporaryDirectory(prefix='veros-ad-', dir=self.directory)
            data = Path(self._temporary.name) / f'{index}.npz'
            import zipfile
            with zipfile.ZipFile(data, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
                for number, leaf in enumerate(leaves):
                    with archive.open(f'leaf_{number}.npy', 'w', force_zip64=True) as output:
                        np.save(output, np.asarray(jax.device_get(leaf)), allow_pickle=False)
            size = data.stat().st_size
            self._disk_bytes += size
            self.statistics['disk_bytes_written'] += size
        else:
            raise ValueError('Checkpoint storage must be ram or disk')
        self._checkpoints[index] = (storage, data, size)
        self._counts[storage] += 1
        self.statistics[f'{storage}_saves'] += 1
        for tier, size in (('ram', self._ram_bytes), ('disk', self._disk_bytes)):
            count = self._counts[tier]
            self.statistics[f'peak_{tier}_checkpoints'] = max(self.statistics[f'peak_{tier}_checkpoints'], count)
            self.statistics[f'peak_{tier}_bytes'] = max(self.statistics[f'peak_{tier}_bytes'], size)

    def restore(self, index):
        """Materialize a saved carry on the current JAX device."""
        import jax
        import numpy as np
        self._require_open()
        storage, data, size = self._checkpoints[index]
        if storage == 'ram':
            leaves = jax.device_put(data)
        else:
            leaves = []
            with np.load(data, allow_pickle=False) as archive:
                for number, (shape, dtype) in enumerate(self._schema):
                    leaf = archive[f'leaf_{number}']
                    if leaf.shape != shape or leaf.dtype != dtype:
                        raise ValueError('Disk checkpoint shapes or dtypes differ from the template')
                    leaves.append(jax.device_put(leaf))
            self.statistics['disk_bytes_read'] += size
        self.statistics[f'{storage}_restores'] += 1
        return jax.tree.unflatten(self._structure, leaves)

    def drop(self, index):
        """Release a slot and remove its file when stored on disk."""
        self._require_open()
        storage, data, size = self._checkpoints.pop(index)
        self._counts[storage] -= 1
        if storage == 'disk':
            data.unlink()
            self._disk_bytes -= size
        else:
            self._ram_bytes -= size
