# pretrain_pasgen.py
from __future__ import annotations
import dotenv
import os
from pathlib import Path

dotenv.load_dotenv()

from pasgen.paths import repo_root

REPO_ROOT = repo_root()
pasgen_dir = Path(os.getenv("PASGEN_DIR", REPO_ROOT)).resolve()

from pasgen.util.train import (
    TeeLogger, snapshot_run, save_checkpoint, find_latest_checkpoint,
    load_checkpoint, build_optimizer, count_parameters, load_encoder
)
from pasgen.util.data import load_dataset, collate, IRDataset
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from pasgen.method.pasgen import PASGeN
import torch, argparse, os, sys, json, datetime, time
from tqdm import tqdm

def make_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    # --- data ---------------------------------------------------------
    p.add_argument('--metadata',      required=True)
    p.add_argument('--spectra-dir',   required=True)
    p.add_argument('--geom-dir',      required=True)
    p.add_argument('--elem-attr',     default='assets/embeddings/matscholar-embedding.json')
    p.add_argument('--all-conformers', action='store_true')
    # --- model / train -----------------------------------------------
    p.add_argument('--encoder', choices=['mpnn', 'dimenet'],
                   default='mpnn')
    p.add_argument('--augment', action='store_true')
    p.add_argument('--dim-emb',        type=int, default=128)
    p.add_argument('--dim-state-emb',  type=int, default=16)
    p.add_argument('--loss',           choices=['sid','mse_pearson',
                                               'cosine','cosine_mse'],
                   default='mse_pearson')
    p.add_argument('--mpnn-hidden',    type=int, default=128,
                   help='Hidden dimensionality for the MPNN encoder')
    p.add_argument('--mpnn-steps',     type=int, default=2,
                   help='Message passing steps for the MPNN encoder')
    p.add_argument('--dimenet-hidden', type=int, default=128,
                   help='Hidden dimensionality for the DimeNet++ encoder')
    p.add_argument('--dimenet-blocks', type=int, default=3,
                   help='Number of interaction blocks for the DimeNet++ encoder')
    p.add_argument('--painn-hidden', type=int, default=128,
                   help='Hidden dimensionality for the PAINN encoder')
    p.add_argument('--painn-interactions', type=int, default=3,
                   help='Number of PAINN interaction/mixing layers')
    p.add_argument('--painn-rbf', type=int, default=64,
                   help='Number of radial basis functions for PAINN')
    p.add_argument('--painn-cutoff', type=float, default=5.0,
                   help='Cutoff distance (Å) for the PAINN neighbor graph')
    p.add_argument('--painn-max-neighbors', type=int, default=None,
                   help='Optional cap on PAINN neighbors per node; defaults to radius_graph behavior')
    p.add_argument('--batch-size',     type=int, default=32)
    p.add_argument('--epochs',         type=int, default=400)
    p.add_argument('--checkpoint-interval', type=int, default=5)
    p.add_argument('--lr',             type=float, default=5e-4, help='Optimizer learning rate')
    p.add_argument('--lambda-consistency', type=float, default=0.1,
                   help='Weight for conformer consistency loss (pretrain regularizer)')
    p.add_argument('--val-conformer-avg', type=int, default=1,
                   help='Average predictions over N random conformers at validation time')
    p.add_argument('--lr-schedule', choices=['none', 'decay_after_10'], default='none',
                   help='Optional learning rate schedule; "decay_after_10" keeps the base LR for 10 epochs then multiplies by 0.1')
    # --- misc ---------------------------------------------------------
    p.add_argument('--save-dir',       default='save_pretrain')
    p.add_argument('--resume',         action='store_true')
    p.add_argument('--random-seed',    type=int, default=0)
    # --- perf/profiling -----------------------------------------------
    p.add_argument('--profile', action='store_true', help='Enable per-epoch timing and I/O profiling')
    p.add_argument('--amp', action='store_true', help='Enable automatic mixed precision (AMP)')
    p.add_argument('--tf32', action='store_true', default=True, help='Enable TF32 matmul/cudnn on Ampere+ GPUs')
    p.add_argument('--cudnn-benchmark', action='store_true', default=True, help='Enable cuDNN benchmark for faster kernels')

    # --- early stopping -------------------------------------------------
    p.add_argument('--patience',       type=int, default=20)
    p.add_argument('--min-delta',      type=float, default=0.0001)

    # --- chemprop -------------------------------------------------------
    p.add_argument('--chemprop', action='store_true', help='Use chemprop calculated dataset')
    p.add_argument('--total-limit', type=int, default=None, help='Limit the total number of molecules to load')
    p.add_argument('--wavenum-min', type=int, default=500, help='Minimum wavenumber to use')
    p.add_argument('--wavenum-max', type=int, default=3500, help='Maximum wavenumber to use')
    p.add_argument('--print-dataset-info', action='store_true', help='Print dataset information and quit')

    return p
    
# ---------------------------------------------------------------------
def train_epoch(model, loader, optim, scheduler=None, profile=False, amp=False, lambda_consistency: float = 0.1):
    model.train()
    return model.fit(loader, optim, scheduler=scheduler, profile=profile, use_amp=amp,
                     lambda_consistency=lambda_consistency)

def validate_epoch(model, loader, profile=False, amp=False):
    model.eval()
    with torch.no_grad():
        return model.validate(loader, profile=profile, use_amp=amp)

# ---------------------------------------------------------------------
def main():
    args = make_argparser().parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    status_file = os.path.join(args.save_dir, 'pretrain_status.json')

    existing_status = None
    if os.path.isfile(status_file):
        try:
            with open(status_file, 'r') as f:
                existing_status = json.load(f)
        except Exception:
            existing_status = None

    state = (existing_status or {}).get('status')
    if state == 'completed':
        print("Pre-training already marked as completed; skipping run. Delete "
              f"'{status_file}' to force a new pre-training session.")
        return
    if state == 'running' and not args.resume:
        print("Detected a previous pre-training run still marked as running. "
              "Re-run with --resume to continue or delete the status file to restart.")
        return

    sys.stdout = TeeLogger(os.path.join(args.save_dir, 'pretrain.log'))

    snapshot_run(args.save_dir, args, args.metadata)
    torch.manual_seed(args.random_seed)

    # Enable dataset I/O profiling via env so IRDataset picks it up
    if args.profile:
        os.environ['PASGEN_PROFILE'] = '1'

    # Backend speed knobs
    if torch.cuda.is_available():
        if args.tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            try:
                torch.set_float32_matmul_precision('high')
            except Exception:
                pass
        if args.cudnn_benchmark:
            torch.backends.cudnn.benchmark = True
    print(f"AMP: {args.amp}, TF32: {getattr(torch.backends.cuda.matmul, 'allow_tf32', None)}, cuDNN benchmark: {torch.backends.cudnn.benchmark}")

    # ---------- load data --------------------------------------------
    from pasgen.util.chem import load_elem_attrs
    elem_attrs = load_elem_attrs(args.elem_attr)
    
    if args.encoder == 'mpnn':
        bohr = False
        first_conf_only = True
        consistency = False
    else:
        bohr = True
        first_conf_only = False
        consistency = True
    
    print(f'Using first conformer only: {first_conf_only}')
    
    dimension = 'fused'
    
    print(f'Loading dataset with {args.encoder} encoder ({dimension})...')
    # Quick path diagnostics to help debug empty datasets on HPC
    try:
        import glob
        proc_root = os.getenv('PROCESSED_DATA_DIR')
        data_type = 'chemprop' if args.chemprop else 'nist'
        exp_pt_dir = os.path.join(proc_root if proc_root else '', dimension, data_type)
        n_pts = len(glob.glob(os.path.join(exp_pt_dir, '*.pt'))) if proc_root else -1
        n_json = len(glob.glob(os.path.join(args.spectra_dir, '*.json')))
        print(f"Resolved PROCESSED_DATA_DIR={proc_root}")
        print(f"Expected PT dir={exp_pt_dir} (count={n_pts if n_pts>=0 else 'N/A'})")
        print(f"Spectra dir={args.spectra_dir} (jsons={n_json})")
        print(f"Metadata path={args.metadata} (exists={os.path.isfile(args.metadata)})")
    except Exception:
        pass
    ds = load_dataset(
        path_metadata=args.metadata,
        path_ir_spect=args.spectra_dir,
        idx_inchi=3, idx_ir_id=0, idx_cas=1, idx_inchikey=4,
        idx_smiles=5,
        elem_attrs=elem_attrs,
        dimension=dimension,
        geom_dir=args.geom_dir,
        all_conformers=args.all_conformers,
        consensus=(args.encoder=='consensus'),
        augment=args.augment,
        chemprop=args.chemprop,
        total_limit=args.total_limit,
        wavenum_min=args.wavenum_min,
        wavenum_max=args.wavenum_max,
        bohr=bohr,
        first_conf_only=first_conf_only,
        consistency=consistency
    )
        
    tr, va = ds.split(0.9, args.random_seed)
    print(f"Training set: {len(tr)} samples")
    print(f"Validation set: {len(va)} samples")

    if len(tr) == 0 or len(va) == 0:
        print("Error: training or validation set is empty. Exiting.")
        sys.exit(1)

    def print_nn_percentiles(ds, n_batches=50, label=''):
        import torch, numpy as np
        from torch.utils.data import DataLoader
        from pasgen.util.data import collate

        loader = DataLoader(ds, batch_size=1, collate_fn=collate, shuffle=True)
        vals = []
        for i, (g, *_ ) in enumerate(loader):
            D = torch.cdist(g.pos, g.pos)
            D += torch.eye(D.size(0), device=D.device) * 1e9  # mask self
            nn = D.min(dim=1).values  # nearest neighbor for each atom
            q = torch.quantile(nn, torch.tensor([0.05, 0.50, 0.95], device=nn.device))
            vals.append(q.cpu().numpy())
            if i+1 >= n_batches: break
        arr = np.mean(np.stack(vals), axis=0)
        print(f"{label} NN distances: [{arr[0]:.3f} {arr[1]:.3f} {arr[2]:.3f}]")
        print(f"{label} Unit guess: {'Å' if arr[1] < 2.0 else 'bohr?'} (median={arr[1]:.2f})")
    
    if bohr:
        print_nn_percentiles(tr, label='Train')
        print_nn_percentiles(va, label='Val')


    print('Making data loaders...')
    # Tunable DataLoader knobs via environment for HPC
    import os as _os
    def _b(name: str, default: str) -> bool:
        try:
            return bool(int(_os.environ.get(name, default)))
        except Exception:
            return default == '1'
    nw = int(_os.environ.get('PASGEN_DATALOADER_WORKERS', '8'))
    vw = int(_os.environ.get('PASGEN_VALID_WORKERS',  '4'))
    prefetch = int(_os.environ.get('PASGEN_PREFETCH', '2'))
    pin = _b('PASGEN_PIN_MEMORY', '1')
    persist = _b('PASGEN_PERSISTENT_WORKERS', '1')

    tr_loader = DataLoader(tr,
                           batch_size=args.batch_size,
                           shuffle=True,
                           collate_fn=collate,
                           num_workers=nw,
                           pin_memory=pin,
                           prefetch_factor=max(2, prefetch),
                           persistent_workers=persist)
    va_loader = DataLoader(va,
                           batch_size=args.batch_size,
                           num_workers=vw,
                           collate_fn=collate,
                           pin_memory=pin,
                           prefetch_factor=max(2, prefetch // 2),
                           persistent_workers=persist)
    print('Data loaders ready.')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # ---------- model ------------------------------------------------
    mol_enc = load_encoder(
        args.encoder,
        tr,
        args.dim_emb,
        args.dim_state_emb,
        mpnn_hidden=args.mpnn_hidden,
        mpnn_steps=args.mpnn_steps,
        dimenet_hidden=args.dimenet_hidden,
        dimenet_blocks=args.dimenet_blocks,
        painn_hidden=args.painn_hidden,
        painn_interactions=args.painn_interactions,
        painn_num_rbf=args.painn_rbf,
        painn_cutoff=args.painn_cutoff,
        painn_max_neighbors=args.painn_max_neighbors
    )
    model   = PASGeN(mol_enc, tr.dim_state_encoding,
                     args.dim_emb, args.dim_state_emb,
                     tr.len_spect, loss=args.loss).to(device)
    optim   = build_optimizer(model, lr=args.lr)

    print(f'Total  params: {count_parameters(model)[0]:,}')
    print(f'Trainable     : {count_parameters(model)[1]:,}')

    if args.print_dataset_info:
        quit()

    scheduler = None
    if args.lr_schedule == 'decay_after_10':
        steps_per_epoch = len(tr_loader)
        if steps_per_epoch == 0:
            raise RuntimeError("Cannot configure LR scheduler: training loader has zero batches.")
        warm_steps = 10 * steps_per_epoch
        def _two_stage(step: int):
            return 1.0 if step < warm_steps else 0.1
        scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda=_two_stage)
        print(f'LR schedule enabled: epochs 0-9 use lr={args.lr:.2e}, epoch 10+ use lr={args.lr * 0.1:.2e}')

    start_ep = 0
    best_val = 1e9
    best_model_state = None
    if args.resume:
        ckpt = find_latest_checkpoint('pretrain', 0, args.save_dir)
        if ckpt:
            start_ep, best_val, _, best_model_state = load_checkpoint(ckpt, model, optim, device, scheduler=scheduler)
            if best_model_state is not None:
                best_model_state = {k: v.clone() for k, v in best_model_state.items()}
        elif state == 'running':
            print("No checkpoint found to resume from; starting fresh.")

    tb = SummaryWriter(args.save_dir + '/runs')
    run_start_ts = datetime.datetime.now().isoformat()
    running_status = {
        'status': 'running',
        'updated': run_start_ts,
        'epoch_started': start_ep + 1
    }
    try:
        with open(status_file, 'w') as f:
            json.dump(running_status, f)
    except Exception as exc:
        print(f"Warning: failed to update status file '{status_file}': {exc}")
    patience_counter = 0
    last_epoch = start_ep - 1
    run_success = False
    try:
        for epoch in range(start_ep, args.epochs):
            last_epoch = epoch
            t0 = time.perf_counter()
            print(f'Starting epoch... ')
            tl = train_epoch(model, tr_loader, optim, scheduler=scheduler,
                             profile=args.profile, amp=args.amp,
                             lambda_consistency=args.lambda_consistency)
            # Compute val metrics in a single pass to avoid inconsistencies
            metrics = model._compute_metrics(va_loader, use_amp=args.amp, conformer_avg=max(1, args.val_conformer_avg))
            vl   = float(metrics.get('loss', float('nan')))
            vmse = float(metrics.get('mse', float('nan')))
            vprs = float(metrics.get('pearson', float('nan')))
            # keep tl and vl to 3 d.p.
            tl = round(tl, 5)
            vl = round(vl, 5)
            tb.add_scalars('loss', {'train': tl, 'val': vl}, epoch)
            current_lr = optim.param_groups[0]['lr']
            tb.add_scalar('lr', current_lr, epoch)
            t1 = time.perf_counter()
            print(f'Epoch {epoch+1:03d}: train {tl:.3f} – val {vl:.3f} (val_mse={vmse:.3f}, val_pearson={vprs:.3f})')
            if scheduler is not None:
                print(f'Current learning rate: {current_lr:.2e}')
            print(f'Epoch timing: total {t1 - t0:.2f}s')
            if args.profile:
                prof = getattr(model, '_last_profile', None)
                if prof:
                    def fmt(d):
                        return f"avg={d['avg']*1000:.1f}ms p95={d['p95']*1000:.1f}ms"
                    parts = [
                        f"wait_next({fmt(prof['wait_next'])})",
                        f"h2d({fmt(prof['h2d'])})",
                        f"fwd1({fmt(prof['fwd1'])})",
                        f"fwd2({fmt(prof['fwd2'])})",
                        f"loss({fmt(prof['loss'])})",
                        f"bwd({fmt(prof['bwd'])})",
                        f"opt({fmt(prof['opt'])})",
                    ]
                    io = prof.get('dataset_io')
                    if io:
                        parts.append(
                            f"io(loads={io['loads']}, time={io['time_s']:.2f}s, hit={io['cache_hit_rate']*100:.1f}% , thr={io['throughput_mb_s']:.1f}MB/s)"
                        )
                    print(' | '.join(parts))
                # Lightweight validation prediction stats on first batch
                try:
                    with torch.no_grad():
                        vb = next(iter(va_loader))
                        g1, _, s, yb, mb, _ = vb
                        g1 = g1.to(device); s = s.to(device)
                        preds, _ = model(g1, s)
                        p = preds.detach().cpu()
                        print(f"val_pred_stats: min={p.min():.4f} max={p.max():.4f} mean={p.mean():.4f} std={p.std():.4f}")
                        # Also inspect decoder pre-activation inputs to see if we saturated sigmoid
                        def _hook(module, inputs, output):
                            try:
                                tin = inputs[0].detach().flatten()
                                print(f"val_decoder_in: min={tin.min():.4f} max={tin.max():.4f} mean={tin.mean():.4f} std={tin.std():.4f}")
                            except Exception:
                                pass
                        h = model.spect_decoder.fc2.register_forward_hook(_hook)
                        _ = model(g1, s)
                        h.remove()
                except Exception:
                    pass

            if vl < best_val:
                best_val = vl
                best_model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save(best_model_state,
                           os.path.join(args.save_dir, 'best_model.pt'))
                patience_counter = 0
                print(f'New best validation loss: {best_val:.3f}')
                save_checkpoint(model, optim, epoch, 0, 'pretrain_best', best_val, patience_counter,
                                best_model_state, scheduler, checkpoint_dir=args.save_dir)
            else:
                patience_counter += 1
                print(f'{patience_counter} / {args.patience} epochs without improvement')
                if patience_counter >= args.patience:
                    print(f'Early stopping at epoch {epoch+1}')
                    break

            if (epoch+1) % args.checkpoint_interval == 0:
                save_checkpoint(model, optim, epoch, 0, 'pretrain', best_val, 0,
                                best_model_state, scheduler, checkpoint_dir=args.save_dir)
        val_preds = model.predict(va_loader)
        val_preds_dir = os.path.join(args.save_dir, 'val_preds')
        os.makedirs(val_preds_dir, exist_ok=True)
        for i in tqdm(range(val_preds.shape[0]), desc="Saving predictions"):
            data = va.data[i]
            preds_dir = os.path.join(val_preds_dir, f'preds_ir_spectrum_{args.encoder}/{data.data_id}')
            os.makedirs(preds_dir, exist_ok=True)
            fname = f'{data.data_id}.png'
            if i % 10 == 0:
                data.draw_prediction(preds_dir, fname, val_preds[i].numpy(), data.transmittances_masked.numpy())
        run_success = True
        print('Pre-training finished.')
    finally:
        tb.close()
        status_payload = {
            'status': 'completed' if run_success else 'interrupted',
            'updated': datetime.datetime.now().isoformat(),
            'best_val_loss': best_val,
            'epochs_trained': max(last_epoch + 1, 0)
        }
        try:
            with open(status_file, 'w') as f:
                json.dump(status_payload, f)
        except Exception as exc:
            print(f"Warning: failed to finalize status file '{status_file}': {exc}")

if __name__ == '__main__':
    main()
