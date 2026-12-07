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
        data = [jax.device_put(leaf, device=device, may_alias=False) for leaf in leaves]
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
