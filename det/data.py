from torch.utils.data import DataLoader
from detectron2.data import DatasetCatalog, DatasetMapper
from detectron2.data.build import trivial_batch_collator, worker_init_reset_seed
from detectron2.data.common import DatasetFromList, MapDataset
from detectron2.data.samplers import TrainingSampler
from detectron2.utils import comm

from .datasets import dataset_root
from .dndt import DNDT


def local_batch_size(total, world_size, rank):
    if total < world_size:
        raise ValueError("SOLVER.IMS_PER_BATCH must be at least the number of workers across GPUs.")
    size, extra = divmod(total, world_size)
    return size + int(rank < extra)


class SourceMapper:
    def __init__(self, cfg):
        self.mapper = DatasetMapper(cfg, is_train=True)
        self.dndt = DNDT(dataset_root() / cfg.DET.DNDT.FLARE_DIR, cfg.INPUT.FORMAT)

    def __call__(self, record):
        daytime = self.mapper(record)
        night_like = dict(daytime, image=self.dndt(daytime["image"]))
        return daytime, night_like


def build_loader(cfg, *, source):
    name = cfg.DATASETS.TRAIN[0] if source else cfg.DATASETS.TARGET[0]
    mapper = SourceMapper(cfg) if source else DatasetMapper(cfg, is_train=True)
    world = comm.get_world_size()
    local = local_batch_size(cfg.SOLVER.IMS_PER_BATCH, world, comm.get_rank())
    records = DatasetFromList(DatasetCatalog.get(name), copy=False)
    return DataLoader(
        MapDataset(records, mapper),
        batch_size=local,
        sampler=TrainingSampler(len(records)),
        num_workers=cfg.DATALOADER.NUM_WORKERS,
        collate_fn=trivial_batch_collator,
        worker_init_fn=worker_init_reset_seed,
    )
