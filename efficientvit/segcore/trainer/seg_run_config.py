from efficientvit.apps.trainer.run_config import RunConfig

__all__ = ["SegRunConfig"]


class SegRunConfig(RunConfig):
    ignore_index: int
    label_smooth: float

    @property
    def none_allowed(self):
        return super().none_allowed
