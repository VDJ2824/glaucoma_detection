"""Registered weighted CE for diagnostics and opt-in weighted experiments; baseline unchanged."""
import numpy as np
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package='glaucoma_segmentation_debug')
class WeightedSparseCE(tf.keras.losses.Loss):
    """Pixel CE weighted by true class, normalized by pixel-weight sum per image."""
    def __init__(self, class_weights=(1.0,1.0,4.0), name='weighted_sparse_ce', reduction='sum_over_batch_size', **kwargs):
        super().__init__(name=name,reduction=reduction,**kwargs)
        if len(class_weights)!=3 or not np.isfinite(class_weights).all() or min(class_weights)<=0:
            raise ValueError('Three positive finite class weights required')
        self.class_weights=tuple(float(w) for w in class_weights)

    def call(self,y_true,y_pred):
        targets=tf.cast(y_true,tf.int32)
        ce=tf.keras.losses.sparse_categorical_crossentropy(targets,y_pred)
        weights=tf.gather(tf.constant(self.class_weights,dtype=ce.dtype),targets)
        return tf.math.divide_no_nan(tf.reduce_sum(ce*weights,axis=(1,2)),tf.reduce_sum(weights,axis=(1,2)))

    def get_config(self):
        return {**super().get_config(),'class_weights':list(self.class_weights)}
