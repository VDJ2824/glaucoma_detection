"""Serializable class-1 metrics for sparse integer labels / two-class outputs.

Imported only when constructing/compiling/recovering a VGG baseline.
"""
import tensorflow as tf


def _class_one(y_true, y_pred):
    return tf.cast(tf.reshape(y_true, [-1]), tf.float32), y_pred[:,1]


@tf.keras.utils.register_keras_serializable(package='glaucoma')
class ClassOnePrecision(tf.keras.metrics.Precision):
    def update_state(self, y_true, y_pred, sample_weight=None):
        return super().update_state(*_class_one(y_true,y_pred), sample_weight=sample_weight)


@tf.keras.utils.register_keras_serializable(package='glaucoma')
class ClassOneRecall(tf.keras.metrics.Recall):
    def update_state(self, y_true, y_pred, sample_weight=None):
        return super().update_state(*_class_one(y_true,y_pred), sample_weight=sample_weight)


@tf.keras.utils.register_keras_serializable(package='glaucoma')
class ClassOneAUC(tf.keras.metrics.AUC):
    def update_state(self, y_true, y_pred, sample_weight=None):
        return super().update_state(*_class_one(y_true,y_pred), sample_weight=sample_weight)
