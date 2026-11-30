from feast import Entity, ValueType

# One row per hospital encounter (stable key from the source dataset)
encounter = Entity(
    name="encounter",
    join_keys=["encounter_id"],
    value_type=ValueType.INT64,
    description="Hospital encounter (UCI Diabetes 130-US encounter_id)",
)
