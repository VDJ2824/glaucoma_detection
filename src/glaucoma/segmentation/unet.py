"""Small three-class U-Net and finite, training-only augmented input batches."""
import math
import numpy as np
import tensorflow as tf

from glaucoma.segmentation.unet_data import augment_pair, load_sample


@tf.keras.utils.register_keras_serializable(package='glaucoma_segmentation')
def segmentation_loss(y_true, y_pred):
    targets = tf.cast(y_true, tf.int32)
    ce = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(targets, y_pred), axis=(1, 2))
    foreground = tf.one_hot(targets, 3)[..., 1:]
    predicted = y_pred[..., 1:]
    intersection = tf.reduce_sum(foreground * predicted, axis=(1, 2))
    denominator = tf.reduce_sum(foreground + predicted, axis=(1, 2))
    dice = (2 * intersection + 1e-6) / (denominator + 1e-6)
    return ce + 1 - tf.reduce_mean(dice, axis=-1)


def _dice(y_true, y_pred, cup=False):
    truth = tf.cast(y_true, tf.int32)
    prediction = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
    truth = tf.cast(truth == 2 if cup else truth > 0, tf.float32)
    prediction = tf.cast(prediction == 2 if cup else prediction > 0, tf.float32)
    intersection = tf.reduce_sum(truth * prediction, axis=(1, 2))
    total = tf.reduce_sum(truth + prediction, axis=(1, 2))
    return tf.math.divide_no_nan(2 * intersection, total)  # empty prediction with nonempty reference scores zero


@tf.keras.utils.register_keras_serializable(package='glaucoma_segmentation')
def disc_dice(y_true, y_pred):
    return _dice(y_true, y_pred)


@tf.keras.utils.register_keras_serializable(package='glaucoma_segmentation')
def cup_dice(y_true, y_pred):
    return _dice(y_true, y_pred, cup=True)


@tf.keras.utils.register_keras_serializable(package='glaucoma_segmentation')
def mean_disc_cup_dice(y_true, y_pred):
    return (disc_dice(y_true, y_pred) + cup_dice(y_true, y_pred)) / 2


def build_unet(size=(512, 512), base_filters=16, learning_rate=0.001):
    if len(size) != 2 or any(int(n) != n or n < 8 or n % 8 for n in size) or base_filters < 1:
        raise ValueError('U-Net dimensions must be positive multiples of 8; filters must be positive')
    def block(x, filters):
        for _ in range(2):
            x = tf.keras.layers.Conv2D(filters, 3, padding='same', activation='relu', kernel_initializer='he_normal')(x)
        return x
    inputs = tf.keras.Input((*size, 3), name='rgb')
    x, skips = inputs, []
    for multiplier in (1, 2, 4):
        x = block(x, base_filters * multiplier)
        skips.append(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)
    x = block(x, base_filters * 8)
    for multiplier, skip in zip((4, 2, 1), reversed(skips)):
        x = tf.keras.layers.UpSampling2D(2, interpolation='nearest')(x)
        x = tf.keras.layers.Conv2D(base_filters * multiplier, 2, padding='same', activation='relu')(x)
        x = block(tf.keras.layers.Concatenate()([x, skip]), base_filters * multiplier)
    output = tf.keras.layers.Conv2D(3, 1, activation='softmax', name='background_rim_cup')(x)
    model = tf.keras.Model(inputs, output, name='rimone_small_unet')
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate), loss=segmentation_loss,
                  metrics=[disc_dice, cup_dice, mean_disc_cup_dice])
    return model


def make_dataset(frame, image_root, mask_root, settings, split, *, augment=True):
    """Only train/validation rows are selectable here; final partial batch retained."""
    if split not in {'train', 'validation'}:
        raise ValueError('Training data loader cannot access the test partition')
    selected = frame.loc[frame.split.eq(split)].sort_values('image_id').copy()
    if selected.empty:
        raise ValueError(f'No {split} data')
    size, batch_size = tuple(settings['input_size']), int(settings['batch_size'])
    if batch_size < 1:
        raise ValueError('Positive batch size required')
    epoch = 0
    def generator():
        nonlocal epoch
        rng = np.random.default_rng(settings['seed'] + epoch if split == 'train' else settings['seed'])
        if split == 'train':
            epoch += 1
        order = rng.permutation(len(selected)) if split == 'train' else np.arange(len(selected))
        for offset in range(0, len(order), batch_size):
            images, labels = [], []
            for index in order[offset:offset+batch_size]:
                image, classes, _, _ = load_sample(selected.iloc[index], image_root, mask_root, size)
                if split == 'train' and augment:
                    image, classes = augment_pair(image, classes, rng, **settings['augmentation'])
                images.append(image); labels.append(classes)
            yield np.asarray(images, np.float32), np.asarray(labels, np.int32)
    dataset = tf.data.Dataset.from_generator(generator, output_signature=(
        tf.TensorSpec((None, *size, 3), tf.float32), tf.TensorSpec((None, *size), tf.int32)))
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(math.ceil(len(selected) / batch_size)))
    options = tf.data.Options()
    options.deterministic = True
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    return dataset.with_options(options).prefetch(1)
