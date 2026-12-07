#### Relevant issue or PR

Follow-up for [#889](https://github.com/team-ocean/veros/pull/889).

#### Description of changes

Opening dry columns can change tracer and momentum inventories in a disconnected basin when the initialization pools inventory across the domain. Select component-local pooling to retain those histories in basins outside the opening.

```python
opened = prepared.with_wet_geometry(
    initial, opening_m=75.0, channel=channel_mask, redistribution="components"
)
```

The option uses the existing reference-volume convention and requires each newly wet component to contain prior water. It uses the same wet-face connectivity helper as the adjusted response in #890.

#### Testing done

Nine component tests pass on the published #889 head plus the patch. They cover exact disconnected-basin histories, inventories, fixed-topology derivatives, rest, and a two-step checkpoint pullback. The eight domain-policy tests passed on the first candidate. The follow-up moves only the unchanged shared connectivity helper into the geometry branch. The #890 stack and saved checkpoint follow-ups replay cleanly on top.
