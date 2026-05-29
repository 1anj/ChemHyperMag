import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import Adam
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import os
import pandas as pd
import sys
import logging
import argparse
import datetime
import random
import time

from datasets.data_prepare import load_graph_from_csv_bin_for_splits
from experiments.losses import AutomaticWeightedLoss, InfoNCELoss, MolecularAugmentation
from experiments.model import ChemHyperMag
from experiments.parameters import (
    EarlyStopping,
    collate_molgraphs,
    pos_weight,
    run_a_train_epoch_heterogeneous,
    run_an_eval_epoch_heterogeneous,
    run_an_eval_epoch_heterogeneous_tdc,
    set_random_seed,
)
from experiments.utils import print_args, str2bool


DEFAULT_ADMET_TASKS = [
    'HIA', 'OB', 'p-gp inhibitor', 'p-gp substrates', 'BBB',
    'Respiratory toxicity', 'Hepatotoxicity', 'half-life', 'CL',
    'Cardiotoxicity1', 'Cardiotoxicity10', 'Cardiotoxicity30', 'Cardiotoxicity5',
    'CYP1A2', 'CYP2C19', 'CYP2C9', 'CYP2D6', 'CYP3A4',
    'Acute oral toxicity (LD50)', 'IGC50', 'ESOL', 'logD',
    'Caco-2 permeability', 'PPB',
]

DEFAULT_ADMET_REGRESSION_TASKS = {
    "Caco-2 permeability", "PPB", "Acute oral toxicity (LD50)",
    "IGC50", "ESOL", "logD",
}

TDC_ADMET_TASKS = [
    'AMES', 'BBB_Martins', 'CYP1A2_Veith', 'CYP2C19_Veith',
    'CYP2C9_Substrate_CarbonMangels', 'CYP2C9_Veith',
    'CYP2D6_Substrate_CarbonMangels', 'CYP2D6_Veith',
    'CYP3A4_Substrate_CarbonMangels', 'CYP3A4_Veith',
    'DILI', 'PAMPA_NCATS', 'Pgp_Broccatelli', 'hERG',
    'Caco2_Wang', 'Clearance_Hepatocyte_AZ', 'Half_Life_Obach',
    'HydrationFreeEnergy_FreeSolv', 'LD50_Zhu', 'Lipophilicity_AstraZeneca',
    'PPBR_AZ', 'Solubility_AqSolDB',
]

TDC_ADMET_REGRESSION_TASKS = {
    'Caco2_Wang', 'Clearance_Hepatocyte_AZ', 'Half_Life_Obach',
    'HydrationFreeEnergy_FreeSolv', 'LD50_Zhu', 'Lipophilicity_AstraZeneca',
    'PPBR_AZ', 'Solubility_AqSolDB',
}

TDC_TASK_METRICS = {
    'Half_Life_Obach': 'spearman',
    'Clearance_Hepatocyte_AZ': 'spearman',
    'Lipophilicity_AstraZeneca': 'rmae',
    'Caco2_Wang': 'rmae',
    'HydrationFreeEnergy_FreeSolv': 'rmae',
    'Solubility_AqSolDB': 'rmae',
    'PPBR_AZ': 'rmae',
    'LD50_Zhu': 'rmae',
}

LOWER_IS_BETTER_METRICS = {'rmae', 'rmse', 'mae', 'l1'}


# ========================== DDP Utilities ==========================

def setup_ddp():
    """Initialize the distributed process group."""
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    return local_rank

def cleanup_ddp():
    """Destroy the distributed process group."""
    dist.destroy_process_group()

def is_main_process(args):
    """Check if current process is the main process (rank 0)."""
    if not args.distributed:
        return True
    return args.local_rank == 0

def barrier(args):
    """Synchronize all processes."""
    if args.distributed:
        dist.barrier()

def count_parameters(model):
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def configure_dataset(args):
    """Populate dataset paths, task names, and metric metadata."""
    args.atom_data_field = 'atom'
    args.classification_metric_name = 'roc_auc'
    args.regression_metric_name = 'r2'
    args.mode = 'higher'
    args.tdc_task_metrics = TDC_TASK_METRICS

    if args.dataset == 'tdc_admet_all':
        args.task_name = 'tdc_admet_all'
        args.data_name = 'tdc_admet_all'
        default_bin_path = './datasets/tdc_admet_all.bin'
        default_group_path = './datasets/tdc_admet_all_group.csv'
        args.all_task_list = TDC_ADMET_TASKS
        regression_tasks = TDC_ADMET_REGRESSION_TASKS
    else:
        args.task_name = 'admet'
        args.data_name = 'admet'
        default_bin_path = './datasets/admet.bin'
        default_group_path = './datasets/admet_group.csv'
        args.all_task_list = DEFAULT_ADMET_TASKS
        regression_tasks = DEFAULT_ADMET_REGRESSION_TASKS

    args.bin_path = args.bin_path or default_bin_path
    args.group_path = args.group_path or default_group_path
    args.select_task_list = args.select_task_list or args.all_task_list
    args.select_task_name = []
    args.select_task_index = []

    for index, task_name in enumerate(args.all_task_list):
        if task_name in args.select_task_list:
            args.select_task_index.append(index)
            args.select_task_name.append(task_name)

    if not args.select_task_name:
        raise ValueError("No valid task names were selected for the requested dataset.")

    args.classification_num = sum(task not in regression_tasks for task in args.select_task_name)
    args.regression_num = sum(task in regression_tasks for task in args.select_task_name)

    if args.classification_num and args.regression_num:
        args.task_class = 'classification_regression'
    elif args.classification_num:
        args.task_class = 'classification'
    else:
        args.task_class = 'regression'

    return regression_tasks


def resolve_primary_task(args):
    """Return the primary task name and its index in the selected task view."""
    target_task = args.all_task_list[args.primary_task_index]
    if target_task in args.select_task_name:
        return target_task, args.select_task_name.index(target_task)
    primary_task = args.select_task_name[0]
    return primary_task, 0


def selected_metric_names(args):
    """Return the metric used for each selected task in result order."""
    if args.task_class == 'classification':
        return [args.classification_metric_name] * len(args.select_task_name)
    if args.task_class == 'regression':
        return [
            args.tdc_task_metrics.get(task_name, args.regression_metric_name)
            for task_name in args.select_task_name
        ]

    classification_metrics = [args.classification_metric_name] * args.classification_num
    regression_metrics = [
        args.tdc_task_metrics.get(task_name, args.regression_metric_name)
        for task_name in args.select_task_name[args.classification_num:]
    ]
    return classification_metrics + regression_metrics


def convert_to_optimization_scores(metric_values, metric_names):
    """Convert mixed metrics to a common higher-is-better scale for early stopping."""
    scores = []
    for value, metric_name in zip(metric_values, metric_names):
        value = float(value)
        scores.append(-value if metric_name in LOWER_IS_BETTER_METRICS else value)
    return scores


def weighted_primary_score(metric_values, metric_names, primary_task_index, primary_weight=0.7):
    """Compute the validation score used for early stopping."""
    if not metric_values:
        return 0.0

    optimization_scores = convert_to_optimization_scores(metric_values, metric_names)
    if len(optimization_scores) == 1:
        return optimization_scores[0]

    if primary_task_index >= len(optimization_scores):
        return float(np.mean(optimization_scores))

    other_weight = (1.0 - primary_weight) / (len(optimization_scores) - 1)
    other_scores = (
        optimization_scores[:primary_task_index] +
        optimization_scores[primary_task_index + 1:]
    )
    return primary_weight * optimization_scores[primary_task_index] + other_weight * sum(other_scores)


# ========================== Argument Parsing ==========================

def parse_args() -> argparse.Namespace:
    """
    Parse command line arguments for ChemHyperMag training.
    
    Returns:
        argparse.Namespace: Parsed command line arguments.
    """
    parser = argparse.ArgumentParser(description='Run ChemHyperMag with specified task list.')
    
    # Dataset and tasks
    dataset_group = parser.add_argument_group('Dataset and Tasks')
    dataset_group.add_argument('--dataset', type=str, default='admet', choices=['admet', 'tdc_admet_all'],
                        help='Dataset to use: admet (default) or tdc_admet_all')
    dataset_group.add_argument('--bin_path', type=str, default=None,
                        help='Optional override for the dataset graph cache (.bin)')
    dataset_group.add_argument('--group_path', type=str, default=None,
                        help='Optional override for the dataset split/group csv')
    dataset_group.add_argument('--select_task_list', type=str, nargs='+', default=[], help='List of selected tasks')
    dataset_group.add_argument('--primary_task_index', type=int, default=0, help='Index of the primary task in all_task_list')
    dataset_group.add_argument('--primary_task_weight', type=float, default=1.2, help='Primary uncertainty weighting coefficient')
    dataset_group.add_argument('--use_primary_centered_gate', type=str2bool, default=True, help='Whether to use primary centered gate module')
    dataset_group.add_argument('--use_dynamic_task_selection', type=str2bool, default=True, help='Whether to use dynamic auxiliary task selection')
    dataset_group.add_argument('--similarity_threshold', type=float, default=0.7, help='Cosine similarity threshold for task selection')
    dataset_group.add_argument('--min_aux_tasks', type=int, default=2, help='Minimum number of auxiliary tasks to use')

    # Training
    train_group = parser.add_argument_group('Training Configurations')
    train_group.add_argument('--device', type=int, default=0, help='Which gpu to use if any (default: 0)')
    train_group.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    train_group.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    train_group.add_argument('--num_epochs', type=int, default=200, help='Number of epochs')
    train_group.add_argument('--patience', type=int, default=50, help='Patience for early stopping')
    train_group.add_argument('--batch_size', type=int, default=128, help='Batch size for training')
    
    # Model architecture
    model_group = parser.add_argument_group('Model Architecture')
    model_group.add_argument('--in_feats', type=int, default=42, help='Input atom feature dimension')
    model_group.add_argument('--use_hypergraph', type=str2bool, default=True, help='Whether to use functional group hypergraphs')
    model_group.add_argument('--hyperedge_in_feats', type=int, default=7, help='Input hyperedge feature dimension')
    model_group.add_argument('--hidden_feats', type=int, default=64, help='Hidden feature dimension')
    model_group.add_argument('--molecular_embedding_dim', type=int, default=128, help='Molecular embedding dimension')
    model_group.add_argument('--output_feats', type=int, default=64, help='Output feature dimension')
    model_group.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    model_group.add_argument('--classifier_hidden_feats', type=int, default=128, help='Hidden feature dimension of the classifier')
    
    # ChebNet
    chebnet_group = parser.add_argument_group('ChebNet Settings')
    chebnet_group.add_argument('--use_chebnet', type=str2bool, default=False, help='Use ChebnetII layers')
    chebnet_group.add_argument('--chebnet_K', type=int, default=5, help='ChebNet polynomial order K')

    # Magnetic GNN
    magnetic_group = parser.add_argument_group('Magnetic GNN Settings')
    magnetic_group.add_argument('--use_magnetic', type=str2bool, default=True, help='Use Magnetic Laplacian GCN layers')
    magnetic_group.add_argument('--magnetic_q', type=float, default=1.0, help='Magnetic phase scaling factor q')
    magnetic_group.add_argument('--teleport_tau', type=float, default=0.25, help='Teleportation probability tau for Markov ergodicity')

    # Contrastive Learning
    cl_group = parser.add_argument_group('Contrastive Learning Settings')
    cl_group.add_argument('--use_contrastive', type=str2bool, default=True, help='Use InfoNCE contrastive learning')
    cl_group.add_argument('--contrastive_weight', type=float, default=0.2, help='Weight for contrastive loss')
    cl_group.add_argument('--contrastive_temperature', type=float, default=0.07, help='Temperature parameter tau for InfoNCE')
    cl_group.add_argument('--q_perturb_ratio', type=float, default=0.1, help='Magnetic phase q perturbation ratio for augmentation')
    cl_group.add_argument('--feature_dropout_aug', type=float, default=0.1, help='Feature dropout for augmentation')

    # DDP (Distributed Data Parallel) arguments
    ddp_group = parser.add_argument_group('Distributed Data Parallel')
    ddp_group.add_argument('--distributed', type=str2bool, default=False, help='Enable distributed training (DDP)')
    ddp_group.add_argument('--local_rank', type=int, default=-1, help='Local rank for distributed training (set by torchrun)')

    return parser.parse_args()


def main():
    args = parse_args()
    args.use_uncertainty = True
    
    # ========================== DDP Setup ==========================
    if args.distributed:
        args.local_rank = setup_ddp()
        args.device = f"cuda:{args.local_rank}"
        args.world_size = dist.get_world_size()
    else:
        args.device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
        args.local_rank = 0
        args.world_size = 1

    # ========================== Logging Setup ==========================
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    random_number = random.randint(1000, 9999)
    
    # Only main process handles logging to file and console
    if is_main_process(args):
        log_filename = f"./log/{timestamp}_{random_number}.log"
        os.makedirs(os.path.dirname(log_filename), exist_ok=True)
        logging.basicConfig(filename=log_filename, level=logging.INFO, 
                            format='%(asctime)s - %(levelname)s - %(message)s')
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        console.setFormatter(formatter)
        logging.getLogger('').addHandler(console)
    else:
        # Suppress logging for non-main processes
        log_filename = None
        logging.basicConfig(level=logging.WARNING)

    # ========================== Task Configuration ==========================
    configure_dataset(args)
    
    if is_main_process(args):
        logging.info(f"Dataset: {args.dataset}")
        logging.info(f"Bin path: {args.bin_path}")
        logging.info(f"Group path: {args.group_path}")
        logging.info(f"args.select_task_list: {args.select_task_list}")
        logging.info(f"args.select_task_index: {args.select_task_index}")
        logging.info(f"args.select_task_name: {args.select_task_name}")
        if args.distributed:
            logging.info(f"DDP enabled with {args.world_size} GPUs")

    primary_task, primary_task_index = resolve_primary_task(args)

    if is_main_process(args):
        logging.info(f"Primary Task: {primary_task}, Index: {primary_task_index}")
    
    if is_main_process(args):
        logging.info(f'Classification task: {args.classification_num}, Regression Task: {args.regression_num}')

    result_columns = (
        args.select_task_name + ['group'] +
        args.select_task_name + ['group'] +
        args.select_task_name + ['group']
    )
    results_df = pd.DataFrame(columns=result_columns)

    if is_main_process(args):
        logging.info("Hyperparameters:")
        print_args(args)

    # ========================== Data Loading ==========================
    set_random_seed(3407)
    if is_main_process(args):
        logging.info(f'{args.task_name}')
    
    train_set, val_set, test_set, task_number = load_graph_from_csv_bin_for_splits(
        bin_path=args.bin_path,
        group_path=args.group_path,
        select_task_index=args.select_task_index
    )
    
    if is_main_process(args):
        logging.info(f'Task number: {task_number}')
        logging.info("Molecule graph generation is complete !")

    # ========================== DataLoader with DDP Support ==========================
    if args.distributed:
        # Use DistributedSampler for DDP
        train_sampler = DistributedSampler(train_set, shuffle=True)
        val_sampler = DistributedSampler(val_set, shuffle=False)
        test_sampler = DistributedSampler(test_set, shuffle=False)
        
        train_loader = DataLoader(dataset=train_set, batch_size=args.batch_size, 
                                  sampler=train_sampler, collate_fn=collate_molgraphs)
        val_loader = DataLoader(dataset=val_set, batch_size=args.batch_size, 
                                sampler=val_sampler, collate_fn=collate_molgraphs)
        test_loader = DataLoader(dataset=test_set, batch_size=args.batch_size, 
                                 sampler=test_sampler, collate_fn=collate_molgraphs)
    else:
        # Standard DataLoader for single GPU
        train_loader = DataLoader(dataset=train_set, batch_size=args.batch_size, 
                                  shuffle=True, collate_fn=collate_molgraphs)
        val_loader = DataLoader(dataset=val_set, batch_size=args.batch_size, 
                                shuffle=False, collate_fn=collate_molgraphs)
        test_loader = DataLoader(dataset=test_set, batch_size=args.batch_size, 
                                 collate_fn=collate_molgraphs)
        train_sampler = None

    # ========================== Model Setup ==========================
    class_pos_weight = pos_weight(train_set, classification_num=args.classification_num).to(args.device)
    classification_loss_fns = [
        torch.nn.BCEWithLogitsLoss(reduction='none', pos_weight=class_pos_weight[i])
        for i in range(args.classification_num)
    ]
    regression_loss_fn = torch.nn.MSELoss(reduction='none')
    args.num_tasks_in_use = args.regression_num + args.classification_num

    num_awl_params = args.num_tasks_in_use + (1 if args.use_contrastive else 0)
    training_log = pd.DataFrame(columns=["epoch", "total_loss"] + [f"weight_{i}" for i in range(num_awl_params)])
    
    model = ChemHyperMag(primary_task_index,
                        in_features=args.in_feats,
                        hidden_features=args.hidden_feats,
                        molecular_embedding_dim=args.molecular_embedding_dim,
                        out_features=args.output_feats,
                        dropout=args.dropout,
                        classifier_hidden_features=args.classifier_hidden_feats,
                        device=args.device, num_tasks=task_number,
                        use_primary_centered_gate = args.use_primary_centered_gate,
                        use_chebnet=args.use_chebnet,
                        chebnet_K=args.chebnet_K,
                        use_dynamic_task_selection=args.use_dynamic_task_selection,
                        similarity_threshold=args.similarity_threshold,
                        min_aux_tasks=args.min_aux_tasks,
                        hyperedge_in_features=args.hyperedge_in_feats,
                        magnetic_q=args.magnetic_q,
                        teleport_tau=args.teleport_tau,
                        use_hypergraph=args.use_hypergraph
                       )
    
    if is_main_process(args):
        logging.info(f"Model Architecture:\n{model}")
    
    model.to(args.device)

    # ========================== Wrap Model with DDP ==========================
    if args.distributed:
        model = DDP(model, device_ids=[args.local_rank], output_device=args.local_rank, 
                    find_unused_parameters=True)
        # Get the underlying model for checkpoint saving
        model_without_ddp = model.module
    else:
        model_without_ddp = model

    awl = AutomaticWeightedLoss(
        num=args.num_tasks_in_use, 
        use_uncertainty=args.use_uncertainty, 
        PRIMARY_TASK_INDEX=primary_task_index,
        primary_task_weight=args.primary_task_weight,
        use_contrastive=args.use_contrastive,
        contrastive_base_weight=args.contrastive_weight
    )
    awl.to(args.device)
    
    if is_main_process(args):
        logging.info(f"Uncertainty weight params values: {[param.data.cpu().numpy() for param in awl.parameters()]}")
    
    # ========================== Contrastive Learning Setup ==========================
    contrastive_criterion = None
    molecular_augmentation = None
    
    if args.use_contrastive:
        contrastive_criterion = InfoNCELoss(temperature=args.contrastive_temperature)
        contrastive_criterion.to(args.device)
        
        molecular_augmentation = MolecularAugmentation(
            q_perturb_ratio=args.q_perturb_ratio,
            feature_dropout=args.feature_dropout_aug
        )
        molecular_augmentation.to(args.device)
        
        if is_main_process(args):
            logging.info(f"Contrastive learning enabled:")
            logging.info(f"  - Temperature (tau): {args.contrastive_temperature}")
            logging.info(f"  - Contrastive weight: {args.contrastive_weight}")
            logging.info(f"  - q perturbation ratio: {args.q_perturb_ratio}")
            logging.info(f"  - Feature dropout (aug): {args.feature_dropout_aug}")
    
    # Prepare optimizer parameters
    optimizer_params = [
        {'params': model.parameters(), "lr": args.lr, "weight_decay": args.weight_decay},
        {'params': awl.parameters(), 'weight_decay': 0}
    ]

    optimizer = Adam(optimizer_params)

    # ========================== Calculate & Log Parameters ==========================
    total_params = count_parameters(model) + count_parameters(awl)
    if is_main_process(args):
        logging.info(f"Total Trainable Params: {total_params}")
        logging.info(f"Params (M): {total_params / 1e6:.2f} M")
    
    model_save_path = './checkpoints/{}_early_stop_{}_{}.pth'.format(args.task_name, timestamp, random_number)
    stopper = EarlyStopping(patience=args.patience, task_name=args.task_name, mode=args.mode, filename=model_save_path)

    # ========================== Training Loop ==========================
    epoch_times = []
    
    if is_main_process(args) and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(args.num_epochs):
        start_time = time.time()
        # Set epoch for DistributedSampler (ensures proper shuffling)
        if args.distributed:
            train_sampler.set_epoch(epoch)

        total_loss = run_a_train_epoch_heterogeneous(
            args, epoch, model, train_loader,
            classification_loss_fns, regression_loss_fn, optimizer, awl,
            contrastive_criterion=contrastive_criterion,
            molecular_augmentation=molecular_augmentation,
        )

        weight_values = []
        for param in awl.parameters():
            param_array = param.data.cpu().numpy()
            if param_array.size == 1:
                weight_values.append(param_array.item())
            else:
                weight_values.extend(param_array.flatten())

        if is_main_process(args):
            training_log.loc[epoch] = [epoch + 1, total_loss] + weight_values

        end_time = time.time()
        epoch_times.append(end_time - start_time)

        if args.dataset == 'tdc_admet_all':
            validation_result = run_an_eval_epoch_heterogeneous_tdc(args, model, val_loader)
        else:
            validation_result = run_an_eval_epoch_heterogeneous(args, model, val_loader)

        metric_names = selected_metric_names(args)
        weighted_val_score = weighted_primary_score(
            validation_result,
            metric_names,
            primary_task_index,
        )

        # Only main process handles early stopping and checkpointing
        if is_main_process(args):
            early_stop = stopper.step(weighted_val_score, model_without_ddp)
            logging.info(f'epoch {epoch + 1}/{args.num_epochs}, weighted validation {weighted_val_score:.4f}, best weighted validation {stopper.best_score:.4f} validation result: {validation_result}')
        else:
            early_stop = False

        # Broadcast early_stop decision to all processes
        if args.distributed:
            early_stop_tensor = torch.tensor([1 if early_stop else 0], device=args.device)
            dist.broadcast(early_stop_tensor, src=0)
            early_stop = early_stop_tensor.item() == 1

        if early_stop:
            break

        # Synchronize all processes at end of epoch
        barrier(args)

    # Load best checkpoint on main process, then broadcast to all
    if is_main_process(args):
        stopper.load_checkpoint(model_without_ddp)
    
    # Broadcast weights from main process to all processes in DDP
    if args.distributed:
        for param in model_without_ddp.parameters():
            dist.broadcast(param.data, src=0)
        for buf in model_without_ddp.buffers():
            dist.broadcast(buf.data, src=0)

    # Synchronize model weights after loading checkpoint
    barrier(args)

    if args.dataset == 'tdc_admet_all':
        test_score = run_an_eval_epoch_heterogeneous_tdc(args, model, test_loader)
        train_score = run_an_eval_epoch_heterogeneous_tdc(args, model, train_loader)
        val_score = run_an_eval_epoch_heterogeneous_tdc(args, model, val_loader)
    else:
        test_score = run_an_eval_epoch_heterogeneous(args, model, test_loader)
        train_score = run_an_eval_epoch_heterogeneous(args, model, train_loader)
        val_score = run_an_eval_epoch_heterogeneous(args, model, val_loader)
    
    # ========================== Results ==========================
    if is_main_process(args):
        train_score = [float(x) if hasattr(x, 'item') else x for x in train_score]
        val_score = [float(x) if hasattr(x, 'item') else x for x in val_score]
        test_score = [float(x) if hasattr(x, 'item') else x for x in test_score]

        logging.info(f"Number of tasks: {len(args.select_task_name)}")
        logging.info(f"train_score length: {len(train_score)}, content: {train_score}")
        logging.info(f"val_score length: {len(val_score)}, content: {val_score}")
        logging.info(f"test_score length: {len(test_score)}, content: {test_score}")
        logging.info(f"Expected columns: {len(results_df.columns)}")

        result = train_score + ['training'] + val_score + ['valid'] + test_score + ['test']
        logging.info(f"Result length: {len(result)}")
        logging.info(f"Expected result length: {len(args.select_task_name) * 3 + 3}")

        results_df.loc[0] = result
        logging.info(f'********************************{args.task_name}, result*******************************')

        logging.info(args.select_task_name)
        logging.info(f"training_result: {train_score}")
        logging.info(f"val_result: {val_score}")
        logging.info(f"test_result: {test_score}")
        logging.info(f"use uncertainty loss: {args.use_uncertainty}")
        logging.info(f"Uncertainty weight params values: {[param.data.cpu().numpy() for param in awl.parameters()]}")

        logging.info(f'use primary centered gate: {args.use_primary_centered_gate}')
        logging.info(f'hidden_features:{args.hidden_feats},molecular_embedding_dim:{args.molecular_embedding_dim}, out_features:{args.output_feats},dropout:{args.dropout},batch_size:{args.batch_size},lr:{args.lr}')

        if not os.path.exists("./result"):
            os.makedirs("./result")
        filename = f"./result/{primary_task}_unc{args.use_uncertainty}_gate{args.use_primary_centered_gate}_batch_size{args.batch_size}_dropout_{args.dropout}_res_{timestamp}_{random_number}.csv"
        results_df.to_csv(filename, index=None)
        logging.info(f"Results saved to {filename}")
        logging.info(f"Logs saved to {log_filename}")
        logging.info(f"Model saved to {model_save_path}")
        training_log_filename = f"./result/training_log_{timestamp}_{random_number}.csv"
        training_log.to_csv(training_log_filename, index=False)
        logging.info(f"Training log saved to {training_log_filename}")

        # ========================== Cost Analysis Logging ==========================
        # Ignore the first epoch for time averaging (warmup)
        avg_time_per_epoch = 0.0
        if len(epoch_times) > 1:
            avg_time_per_epoch = np.mean(epoch_times[1:])
        elif epoch_times:
            avg_time_per_epoch = np.mean(epoch_times)
            
        peak_memory = 0.0
        if torch.cuda.is_available():
            peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3) # GB
        else:
            # Fallback to process memory (RSS) using psutil or resource
            try:
                import psutil
                process = psutil.Process(os.getpid())
                # Normalize to GB
                peak_memory = process.memory_info().rss / (1024 ** 3) 
            except ImportError:
                # If psutil not found, try using resource module (standard library)
                try:
                    import resource
                    # getrusage returns kilobytes on Linux, bytes on Mac? 
                    # Actually getrusage maxrss is usually KB (Linux) or bytes (Mac)?
                    # Python docs say: "On Linux, returns kilobytes. On OS X, returns bytes."
                    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    if sys.platform == 'darwin':
                        peak_memory = usage / (1024 ** 3)
                    else:
                        peak_memory = usage / (1024 ** 2) # KB to GB
                except:
                    peak_memory = 0.0
        
        logging.info("===== Computational Cost Metrics =====")
        logging.info(f"Avg Time/epoch (s): {avg_time_per_epoch:.2f}")
        logging.info(f"Peak Memory (GB): {peak_memory:.2f}")
        logging.info(f"Total Params (M): {total_params / 1e6:.2f}")
        logging.info("======================================")

    # ========================== Cleanup ==========================
    if args.distributed:
        cleanup_ddp()


if __name__ == "__main__":
    main()
