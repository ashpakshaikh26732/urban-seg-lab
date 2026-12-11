"""Custom distributed loop shared by FCN, UNet and UNet++."""

import json
from pathlib import Path

import tensorflow as tf

from data.pipeline import build_dataset
from losses import DeepSupervisionLoss, SemanticSegmentationLoss
from metrics import SegmentationMetrics
from models import build_model
from utils.checkpoints import resolve_checkpoint, restore_model
from utils.runtime import create_strategy


class Trainer:
    """Distributed custom training loop with checkpointing and TensorBoard logging.

    Builds the datasets, model, optimizer, loss and metrics under a
    ``tf.distribute`` strategy. Uses ``DeepSupervisionLoss`` for
    ``unet_plus_plus`` and ``SemanticSegmentationLoss`` otherwise.
    """
    def __init__(self, config, resume=None, weights=None):
        """Set up strategy, data, model, optimizer, checkpoint and metrics.

        Args:
            config: A ``TrainingConfig``.
            resume: Optional checkpoint directory or prefix; restores model,
                optimizer and epoch counter.
            weights: Optional weights to load into the model only (no
                optimizer or epoch state). Ignored if ``resume`` is given.

        Raises:
            ValueError: If the global batch size is not divisible by the number
                of replicas, or the train set yields no full batch.
            FileNotFoundError: If dataset files are missing.
        """
        self.config = config
        tf.keras.utils.set_random_seed(config.seed)
        self.strategy = create_strategy(config.strategy)
        if config.batch_size % self.strategy.num_replicas_in_sync:
            raise ValueError(
                "Global batch_size must be divisible by the number of replicas"
            )
        # Validate the data before allocating models or creating output directories.
        train_data = build_dataset(
            config.data_root,
            "train",
            config.image_size,
            config.batch_size,
            augment=config.augment,
            seed=config.seed,
            drop_remainder=True,
        )
        val_data = build_dataset(
            config.data_root, "val", config.image_size, config.batch_size
        )
        if int(tf.data.experimental.cardinality(train_data)) == 0:
            raise ValueError(
                "Training data has fewer examples than the global batch size"
            )
        self.train_data = self.strategy.experimental_distribute_dataset(train_data)
        self.val_data = self.strategy.experimental_distribute_dataset(val_data)
        with self.strategy.scope():
            self.model = build_model(
                config.model, config.input_shape, weights=config.backbone_weights
            )
            self.model(tf.zeros((1, *config.input_shape)), training=False)
            self.optimizer = tf.keras.optimizers.AdamW(
                learning_rate=config.learning_rate, weight_decay=config.weight_decay
            )
            self.optimizer.build(self.model.trainable_variables)
            self.epoch = tf.Variable(0, dtype=tf.int64, trainable=False)
            self.checkpoint = tf.train.Checkpoint(
                model=self.model, optimizer=self.optimizer, epoch=self.epoch
            )
            if resume:
                self.checkpoint.restore(
                    resolve_checkpoint(resume)
                ).assert_existing_objects_matched()
            elif weights:
                restore_model(self.model, weights)
            self.loss_fn = (
                DeepSupervisionLoss()
                if config.model == "unet_plus_plus"
                else SemanticSegmentationLoss()
            )
            self.train_metrics = SegmentationMetrics()
            self.val_metrics = SegmentationMetrics()
            self.train_loss = tf.keras.metrics.Mean(name="train_loss")
            self.val_loss = tf.keras.metrics.Mean(name="val_loss")

    def _step(self, batch, training):
        """Run one per-replica step and update metrics.

        Args:
            batch: Tuple ``(images, labels)`` for this replica.
            training: If True, compute gradients and apply the optimizer
                update; otherwise run inference only.

        The loss is averaged over the global batch size. Metrics are updated
        with the final output when the model returns multiple outputs.
        """
        images, labels = batch
        if training:
            with tf.GradientTape() as tape:
                outputs = self.model(images, training=True)
                per_sample = self.loss_fn.compute_per_sample(labels, outputs)
                loss = tf.nn.compute_average_loss(
                    per_sample, global_batch_size=self.config.batch_size
                )
            gradients = tape.gradient(loss, self.model.trainable_variables)
            self.optimizer.apply_gradients(
                (gradient, variable)
                for gradient, variable in zip(gradients, self.model.trainable_variables)
                if gradient is not None
            )
            metrics, loss_metric = self.train_metrics, self.train_loss
        else:
            outputs = self.model(images, training=False)
            per_sample = self.loss_fn.compute_per_sample(labels, outputs)
            metrics, loss_metric = self.val_metrics, self.val_loss
        predictions = outputs[-1] if isinstance(outputs, (tuple, list)) else outputs
        metrics.update_state(labels, predictions)
        loss_metric.update_state(per_sample)

    @tf.function
    def _train_step(self, batch):
        """Run a training step on all replicas (``tf.function``)."""
        self.strategy.run(self._step, args=(batch, True))

    @tf.function
    def _val_step(self, batch):
        """Run a validation step on all replicas (``tf.function``)."""
        self.strategy.run(self._step, args=(batch, False))

    def train(self):
        """Train from the current epoch to ``config.epochs``.

        Each epoch runs training then validation, writes TensorBoard scalars,
        applies early stopping and LR reduction on ``val_loss``, and saves a
        checkpoint (keeping the latest 5). Also writes ``config.json`` to the
        log directory.

        Raises:
            FileExistsError: If starting from epoch 0 and the checkpoint
                directory already contains a checkpoint.
        """
        config = self.config
        checkpoint_dir = Path(config.checkpoint_dir)
        # Avoid overwriting an existing run unless explicitly resuming it.
        if not int(self.epoch.numpy()) and tf.train.latest_checkpoint(
            str(checkpoint_dir)
        ):
            raise FileExistsError(
                "Checkpoint directory already contains a run; use --resume or a new directory"
            )
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        log_dir = Path(config.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "config.json").write_text(
            json.dumps(config.to_dict(), indent=2) + "\n"
        )
        manager = tf.train.CheckpointManager(
            self.checkpoint, str(checkpoint_dir), max_to_keep=5
        )
        writer = tf.summary.create_file_writer(str(log_dir))
        self.model.optimizer = self.optimizer
        self.model.stop_training = False
        callbacks = tf.keras.callbacks.CallbackList(
            [
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=config.early_stopping_patience
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=0.5,
                    patience=config.lr_patience,
                    min_lr=1e-8,
                ),
            ],
            model=self.model,
            epochs=config.epochs,
        )
        callbacks.on_train_begin()
        try:
            for epoch in range(int(self.epoch.numpy()) + 1, config.epochs + 1):
                callbacks.on_epoch_begin(epoch - 1)
                for metric in (
                    self.train_metrics,
                    self.val_metrics,
                    self.train_loss,
                    self.val_loss,
                ):
                    metric.reset_state()
                for batch in self.train_data:
                    self._train_step(batch)
                for batch in self.val_data:
                    self._val_step(batch)
                logs = {
                    "loss": float(self.train_loss.result()),
                    "val_loss": float(self.val_loss.result()),
                }
                with writer.as_default():
                    for prefix, metric in (
                        ("train", self.train_metrics),
                        ("val", self.val_metrics),
                    ):
                        for name, value in metric.result().items():
                            if value.shape.rank == 0:
                                tf.summary.scalar(f"{prefix}/{name}", value, step=epoch)
                            else:
                                for index, score in enumerate(tf.unstack(value)):
                                    tf.summary.scalar(
                                        f"{prefix}/{name}/{index}", score, step=epoch
                                    )
                    for name, value in logs.items():
                        tf.summary.scalar(name, value, step=epoch)
                callbacks.on_epoch_end(epoch - 1, logs)
                self.epoch.assign(epoch)
                manager.save(checkpoint_number=epoch)
                writer.flush()
                print(
                    f"Epoch {epoch}/{config.epochs}: loss={logs['loss']:.6f}, val_loss={logs['val_loss']:.6f}",
                    flush=True,
                )
                if self.model.stop_training:
                    break
        finally:
            callbacks.on_train_end()
            writer.close()
