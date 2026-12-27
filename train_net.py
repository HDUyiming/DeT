from detectron2.engine import default_argument_parser, default_setup, launch

from det.checkpoint import load_detector
from det.config import load_config
from det.datasets import check_data_paths, register_datasets
from det.evaluation import evaluate
from det.trainer import DeTTrainer


def main(args):
    cfg = load_config(args.config_file, args.opts)
    check_data_paths(cfg, eval_only=args.eval_only)
    default_setup(cfg, args)
    register_datasets(cfg.DET.BENCHMARK)
    if args.eval_only:
        return evaluate(cfg, load_detector(cfg, cfg.MODEL.WEIGHTS))

    trainer = DeTTrainer(cfg)
    trainer.resume_or_load(args.resume)
    trainer.train(trainer.start_iter, trainer.max_iter)


if __name__ == "__main__":
    args = default_argument_parser().parse_args()
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )
