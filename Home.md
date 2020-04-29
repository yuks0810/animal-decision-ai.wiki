#[【画像判定AIアプリ】TensorFlow・Python・Flask](https://www.udemy.com/course/tensorflow-advanced/)
###アプリ概要
- 害獣駆除のために、害獣を画像判定して畑を荒らしに来た害獣の嫌がる音を種類に応じて鳴らす

**Anaconda&Tensorflowをインストール**
https://www.anaconda.com/distribution/
・このリンクからAnaconda for Macをインストール
・インストール後仮想環境を作成して（名前は適当）、その仮想環境下でTensorflowをインストール
　・説明では、Tensorflowのversionは1.14だったがもうインストールできなかったため、とりあえず最新のv2.1.0をインストール
##データの収集
- Python3のurllibライブラリを使って、[Flickr](https://www.flickr.com/)というサイトからくろーりんで写真をDLしてくる。
- [(US ver.)yahooアカウントを登録](https://www.yahoo.com/)して、[FlickrのAPIキー](https://www.flickr.com/services/api/)を取得
- ファイル一覧をAPIで取得してDL
- pythonプログラムでダウンロード

※FlikrのAPIの利用先：https://www.flickr.com/services/api/
####Flickr API作成手順
- 上記のページに飛ぶ
- Create An App（ページ左上）のリンクへ
- Request An API keyというリンクをふむ
- 商用サービスに使う場合はCommercialを選んだほうが良い
    -今回はNon-Commercialで
-適当にtitileとかをつける

API keyが作成されるとこんな感じの画面に
![スクリーンショット 2020-04-06 23.22.41.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/381710/02ad708f-0949-eb2b-abe1-843380024479.png)

##Flickrパッケージをインストール
[pythonの追加パッケージ](https://stuvel.eu/flickrapi)
pythonを使って、画像検索とかできるようになる

```
$ pip install flickrapi  
```
でインストール

- デスクトップに画像を保存するフォルダを作成
Desktop
L animal-ai
   Lmoneky
   Lboar
   Lcrow
- 次にAtomやVScodeなどのeditorを使う（今回はATOM）
- Atomを開いてFile>Add Project Folderから先ほど作ったanimal-aiのフォルダを開く
- animal-aiフォルダの直下にdownload.pyというファイルを作成
- そのフォルダに下記を追加

```python
from flickrapi import FlickrAPI # flickrのAPIを使う
from urllib.request import urlretrieve # クローリングかな？わかんない
from pprint import pprint # データを表示するためのもの
import os, time, sys # os情報を取得

# APIキーの情報
key = "d1c139827feaa05f87fb01d0bd1b4574"
secret = "545553e666ee0040"
wait_time = 1 # リクエストを１秒毎に（攻撃とみなされるかもだから）

# 保存フォルダ
animalname = sys.argv[1] #コマンドラインの入力情報の２番目のパラメータを指す
savedir = "./" + animalname # カレントディレクトリのanimalnameというファイルに保存

flickr = FlickrAPI(key, secret, format='parsed-json')
result = flickr.photos.search(
    text = animalname,
    per_page = 400, # 400このデータ
    media = 'photos',
    sort = 'relevance',
    safe_search = 1,
    extras = 'url_q, licence' #取得したい情報（写真とライセンス）
)

photos = result['photos']
pprint(photos)


```

プログラムの実行

```
$ python download.py monkey
$ python download.py crow
$ python download.py boar
```

するとjpegファイルがDLされる

### loopで写真を保存(クローリング)

### cross_validation（交差検証）用の学習データを作る
・それぞれ必要なパッケージをインストールする

```
$ conda install scikit-lean
$ conda install numpy
$ conda install PIL
```
とか。
PIL間違ってるかも

```
from PIL import Image
import os, glob
import numpy as np
from sklearn import model_selection

classes = ["monkey", "boar", "crow"]
num_classes = len(classes)
image_size = 50

# 画像の読み込み
X = []
Y = []
for index, classlabel in enumerate(classes):
    photos_dir = "./" + classlabel
    files = glob.glob(photos_dir + "/*.jpg")
    for i, file in enumerate(files):
        if i > 184: break
        image = Image.open(file)
        image = image.convert("RGB")
        image = image.resize((image_size, image_size))
        data = np.asarray(image)
        X.append(data)
        Y.append(index)

X = np.array(X)
Y = np.array(Y)

X_train, X_test, Y_train, Y_test = model_selection.train_test_split(X, Y)
xy = (X_train, X_test, Y_train, Y_test)
np.save("./animal.npy", xy)

```
このコードを/Users/username/Desktop/animal-aiのところで実行

```
$  cd ~/Desktop/animal-ai    
```
とかでその場所に行ける

・そうすると、animal-aiフォルダ直下にanimal.npyというファイルが作成される

### 学習とテストを行うファイルを作る

```python
# トレーニング実行コード
from keras.models import Sequential
from keras.layers import Convolution2D, Maxpooling2D
from keras.layers import Activation, Dropout, Flatten, Dense
from keras.utils import np_utils
import numpy as np

classes = ["monkey", "boar", "crow"]
num_classes = len(classes)
image_size = 50

# メインの関数を定義する
# データの正規化：最大値で割ることで、RGBの各値が0~1の中に収まるようになる
def main():
    X_train, x_test, y_train, y_test = np.load("./animal.npy")
    X_train = X_train.astype("float") / 256　# 256階調のRGBデータがある
    x_test = x_test("float") / 256 # 256階調のRGBデータがある

    # one-hot-vector化
    y_train = np_utils.to_categorical(y_train, num_classes)
    y_test = np_utils.to_categorical(y_test,, num_classes)

"""
one-hot-vector: 正解値は1,他は0
[0,1,2]を[1,0,0], [0,1,0], [0,0,1]に変換
0 = monkey
1 = crow
2 = boar
"""

model = model_train(X_train, y_train)
model_eval(model, X_test, y_test)
```

keras.io
ドキュンメントページ(https://keras.io/)

色々な例を見れる：
https://keras.io/getting-started/sequential-model-guide/

kerasのgithub:
https://github.com/keras-team/keras/tree/master/examples

**今回参照するもの:**
https://github.com/keras-team/keras/blob/master/examples/cifar10_cnn.py

実際に学習と最適化に使うコード：

```python

# トレーニング実行コード
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Activation, Dropout, Flatten, Dense
# from keras.utils import np_utils
from tensorflow.python.keras.utils import np_utils
# https://github.com/keras-team/keras/issues/8838#issuecomment-557522458
import numpy as np

classes = ["monkey", "boar", "crow"]
num_classes = len(classes)
image_size = 50

# メインの関数を定義する
# データの正規化：最大値で割ることで、RGBの各値が0~1の中に収まるようになる
def main():
    X_train, X_test, y_train, y_test = np.load("./animal.npy",allow_pickle=True)
    X_train = X_train.astype("float") / 256 # 256階調のRGBデータがある
    X_test = X_test.astype("float") / 256 # 256階調のRGBデータがある

    # one-hot-vector化
    y_train = np_utils.to_categorical(y_train, num_classes)
    y_test = np_utils.to_categorical(y_test, num_classes)

    model = model_train(X_train, y_train)
    model_eval(model, X_test, y_test)

"""
one-hot-vector: 正解値は1,他は0
[0,1,2]を[1,0,0], [0,1,0], [0,0,1]に変換
0 = monkey
1 = crow
2 = boar
"""


def model_train(X, y):
    model = Sequential()
    model.add(Conv2D(32, (3,3), padding='same', input_shape=X.shape[1:]))
    model.add(Activation('relu'))
    model.add(Conv2D(32,(3,3)))
    model.add(Activation('relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    model.add(Conv2D(64,(3,3),padding='same'))
    model.add(Activation('relu'))
    model.add(Conv2D(64,(3,3)))
    model.add(Activation('relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    model.add(Flatten())
    model.add(Dense(512))
    model.add(Activation('relu'))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes))
    model.add(Activation('softmax'))

    opt = tf.keras.optimizers.RMSprop(lr=0.0001, decay=1e-6) # import tensorflowしないと使えなかった

    model.compile(loss='categorical_crossentropy',
                optimizer=opt,
                metrics=['accuracy'])


    model.fit(X, y, batch_size=32, nb_epoch=100)

    # モデルの保存
    model.save('./animal_cnn.h5')

    return model

def model_eval(model, x, y):
    scores = model.evaluate(x, y, verbose=1)
    print('Test Loss: ', scores[0])
    print('Test Accuracy:', scores[1])

if __name__=="__main__":
    main()
```

## 結果
こんな結果が出る

```
Train on 415 samples
Epoch 1/50
415/415 [==============================] - 4s 9ms/sample - loss: 1.1175 - accuracy: 0.3036
Epoch 2/50
415/415 [==============================] - 3s 8ms/sample - loss: 1.0599 - accuracy: 0.4410
Epoch 3/50
415/415 [==============================] - 3s 7ms/sample - loss: 1.0079 - accuracy: 0.4940
Epoch 4/50
415/415 [==============================] - 3s 8ms/sample - loss: 1.0057 - accuracy: 0.4964
Epoch 5/50
415/415 [==============================] - 3s 8ms/sample - loss: 0.9903 - accuracy: 0.5157
Epoch 6/50
415/415 [==============================] - 3s 8ms/sample - loss: 0.9735 - accuracy: 0.5036
Epoch 7/50
415/415 [==============================] - 3s 8ms/sample - loss: 0.9462 - accuracy: 0.5807
Epoch 8/50
415/415 [==============================] - 3s 8ms/sample - loss: 0.9260 - accuracy: 0.5542
Epoch 9/50
415/415 [==============================] - 3s 8ms/sample - loss: 0.9252 - accuracy: 0.5687
Epoch 10/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.8779 - accuracy: 0.5952
Epoch 11/50
415/415 [==============================] - 4s 8ms/sample - loss: 0.8989 - accuracy: 0.5807
Epoch 12/50
415/415 [==============================] - 3s 8ms/sample - loss: 0.8575 - accuracy: 0.6120
Epoch 13/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.8448 - accuracy: 0.6337
Epoch 14/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.8539 - accuracy: 0.6048
Epoch 15/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.8189 - accuracy: 0.6241
Epoch 16/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.7963 - accuracy: 0.6747
Epoch 17/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.8098 - accuracy: 0.6530
Epoch 18/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.7549 - accuracy: 0.6964
Epoch 19/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.7532 - accuracy: 0.6675
Epoch 20/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.7391 - accuracy: 0.6795
Epoch 21/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.6958 - accuracy: 0.7084
Epoch 22/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.7343 - accuracy: 0.6988
Epoch 23/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.7114 - accuracy: 0.7253
Epoch 24/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.7031 - accuracy: 0.6988
Epoch 25/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.6740 - accuracy: 0.7084
Epoch 26/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.6503 - accuracy: 0.7446
Epoch 27/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.6395 - accuracy: 0.7542
Epoch 28/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.6612 - accuracy: 0.7133
Epoch 29/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.6428 - accuracy: 0.7566
Epoch 30/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.6386 - accuracy: 0.7663
Epoch 31/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.5957 - accuracy: 0.7590
Epoch 32/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.6118 - accuracy: 0.7590
Epoch 33/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.5944 - accuracy: 0.7880
Epoch 34/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.5741 - accuracy: 0.7807
Epoch 35/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.5530 - accuracy: 0.7855
Epoch 36/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.5769 - accuracy: 0.7783
Epoch 37/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.5561 - accuracy: 0.7711
Epoch 38/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.5314 - accuracy: 0.8048
Epoch 39/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.5194 - accuracy: 0.8096
Epoch 40/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.5114 - accuracy: 0.8024
Epoch 41/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.5039 - accuracy: 0.8193
Epoch 42/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.5200 - accuracy: 0.7904
Epoch 43/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.4840 - accuracy: 0.8217
Epoch 44/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.5028 - accuracy: 0.7831
Epoch 45/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.4717 - accuracy: 0.8313
Epoch 46/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.4565 - accuracy: 0.8289
Epoch 47/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.4720 - accuracy: 0.8217
Epoch 48/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.4385 - accuracy: 0.8578
Epoch 49/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.4539 - accuracy: 0.8265
Epoch 50/50
415/415 [==============================] - 4s 9ms/sample - loss: 0.3942 - accuracy: 0.8530
139/139 [==============================] - 0s 3ms/sample - loss: 0.7985 - accuracy: 0.5899
Test Loss:  0.7985348718629467
Test Accuracy: 0.58992803
(tf140) y.nakata@nakatayukinoAir animal-ai % python animal_cnn.py
2020-04-07 23:15:59.137013: I tensorflow/core/platform/cpu_feature_guard.cc:142] Your CPU supports instructions that this TensorFlow binary was not compiled to use: AVX2 FMA
2020-04-07 23:15:59.158498: I tensorflow/compiler/xla/service/service.cc:168] XLA service 0x7fb0281b57c0 initialized for platform Host (this does not guarantee that XLA will be used). Devices:
2020-04-07 23:15:59.158537: I tensorflow/compiler/xla/service/service.cc:176]   StreamExecutor device (0): Host, Default Version
WARNING:tensorflow:The `nb_epoch` argument in `fit` has been renamed `epochs`.
Train on 415 samples
Epoch 1/100
415/415 [==============================] - 6s 13ms/sample - loss: 1.1201 - accuracy: 0.3470
Epoch 2/100
415/415 [==============================] - 3s 8ms/sample - loss: 1.0867 - accuracy: 0.4096
Epoch 3/100
415/415 [==============================] - 3s 8ms/sample - loss: 1.0335 - accuracy: 0.4771
Epoch 4/100
415/415 [==============================] - 3s 8ms/sample - loss: 1.0246 - accuracy: 0.4386
Epoch 5/100
415/415 [==============================] - 3s 7ms/sample - loss: 1.0085 - accuracy: 0.4627
Epoch 6/100
415/415 [==============================] - 4s 9ms/sample - loss: 1.0068 - accuracy: 0.4867
Epoch 7/100
415/415 [==============================] - 3s 8ms/sample - loss: 0.9808 - accuracy: 0.4940
Epoch 8/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.9845 - accuracy: 0.5229
Epoch 9/100
415/415 [==============================] - 4s 8ms/sample - loss: 0.9482 - accuracy: 0.5470
Epoch 10/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.9289 - accuracy: 0.5518
Epoch 11/100
415/415 [==============================] - 4s 11ms/sample - loss: 0.9269 - accuracy: 0.5542
Epoch 12/100
415/415 [==============================] - 5s 11ms/sample - loss: 0.9058 - accuracy: 0.5880
Epoch 13/100
415/415 [==============================] - 5s 12ms/sample - loss: 0.8734 - accuracy: 0.5831
Epoch 14/100
415/415 [==============================] - 5s 12ms/sample - loss: 0.8449 - accuracy: 0.6289
Epoch 15/100
415/415 [==============================] - 4s 11ms/sample - loss: 0.8535 - accuracy: 0.6096
Epoch 16/100
415/415 [==============================] - 4s 11ms/sample - loss: 0.8440 - accuracy: 0.6313
Epoch 17/100
415/415 [==============================] - 5s 12ms/sample - loss: 0.8276 - accuracy: 0.6289
Epoch 18/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.8275 - accuracy: 0.6482
Epoch 19/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.7906 - accuracy: 0.6554
Epoch 20/100
415/415 [==============================] - 3s 8ms/sample - loss: 0.7789 - accuracy: 0.6578
Epoch 21/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.7915 - accuracy: 0.6602
Epoch 22/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.7511 - accuracy: 0.6819
Epoch 23/100
415/415 [==============================] - 4s 8ms/sample - loss: 0.7591 - accuracy: 0.6554
Epoch 24/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.7364 - accuracy: 0.7229
Epoch 25/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.7247 - accuracy: 0.7012
Epoch 26/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.7335 - accuracy: 0.6602
Epoch 27/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.6959 - accuracy: 0.7349
Epoch 28/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.6973 - accuracy: 0.6940
Epoch 29/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.6532 - accuracy: 0.7229
Epoch 30/100
415/415 [==============================] - 3s 8ms/sample - loss: 0.6654 - accuracy: 0.7301
Epoch 31/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.6495 - accuracy: 0.7325
Epoch 32/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.6643 - accuracy: 0.7325
Epoch 33/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.6403 - accuracy: 0.7446
Epoch 34/100
415/415 [==============================] - 3s 8ms/sample - loss: 0.5987 - accuracy: 0.7518
Epoch 35/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.5797 - accuracy: 0.7759
Epoch 36/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.6368 - accuracy: 0.7518
Epoch 37/100
415/415 [==============================] - 3s 8ms/sample - loss: 0.5749 - accuracy: 0.7735
Epoch 38/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.5894 - accuracy: 0.7325
Epoch 39/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.5622 - accuracy: 0.7735
Epoch 40/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.5732 - accuracy: 0.7735
Epoch 41/100
415/415 [==============================] - 3s 8ms/sample - loss: 0.5368 - accuracy: 0.7687
Epoch 42/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.5311 - accuracy: 0.7976
Epoch 43/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.5408 - accuracy: 0.7880
Epoch 44/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.5350 - accuracy: 0.7687
Epoch 45/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.5035 - accuracy: 0.8096
Epoch 46/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.5002 - accuracy: 0.7855
Epoch 47/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.4654 - accuracy: 0.8217
Epoch 48/100
415/415 [==============================] - 4s 8ms/sample - loss: 0.4683 - accuracy: 0.8289
Epoch 49/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.4966 - accuracy: 0.7880
Epoch 50/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.4694 - accuracy: 0.8145
Epoch 51/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.4490 - accuracy: 0.8337
Epoch 52/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.4290 - accuracy: 0.8361
Epoch 53/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.4761 - accuracy: 0.7928
Epoch 54/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.4254 - accuracy: 0.8458
Epoch 55/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.4191 - accuracy: 0.8482
Epoch 56/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.4293 - accuracy: 0.8193
Epoch 57/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.3834 - accuracy: 0.8602
Epoch 58/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.4020 - accuracy: 0.8386
Epoch 59/100
415/415 [==============================] - 4s 8ms/sample - loss: 0.4068 - accuracy: 0.8337
Epoch 60/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.3903 - accuracy: 0.8506
Epoch 61/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.3935 - accuracy: 0.8410
Epoch 62/100
415/415 [==============================] - 4s 8ms/sample - loss: 0.3768 - accuracy: 0.8819
Epoch 63/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.3736 - accuracy: 0.8530
Epoch 64/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.3493 - accuracy: 0.8747
Epoch 65/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.3192 - accuracy: 0.8867
Epoch 66/100
415/415 [==============================] - 3s 8ms/sample - loss: 0.3091 - accuracy: 0.8964
Epoch 67/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.3298 - accuracy: 0.8892
Epoch 68/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.3081 - accuracy: 0.8964
Epoch 69/100
415/415 [==============================] - 4s 8ms/sample - loss: 0.3362 - accuracy: 0.8699
Epoch 70/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.2853 - accuracy: 0.8867
Epoch 71/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.2585 - accuracy: 0.9036
Epoch 72/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.2903 - accuracy: 0.8892
Epoch 73/100
415/415 [==============================] - 3s 8ms/sample - loss: 0.2880 - accuracy: 0.8867
Epoch 74/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.2689 - accuracy: 0.9012
Epoch 75/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.2833 - accuracy: 0.8795
Epoch 76/100
415/415 [==============================] - 3s 8ms/sample - loss: 0.2441 - accuracy: 0.9205
Epoch 77/100
415/415 [==============================] - 4s 8ms/sample - loss: 0.2521 - accuracy: 0.9205
Epoch 78/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.2561 - accuracy: 0.9108
Epoch 79/100
415/415 [==============================] - 3s 8ms/sample - loss: 0.2349 - accuracy: 0.9229
Epoch 80/100
415/415 [==============================] - 4s 8ms/sample - loss: 0.2269 - accuracy: 0.9301
Epoch 81/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.2024 - accuracy: 0.9422
Epoch 82/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.2329 - accuracy: 0.9084
Epoch 83/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.2057 - accuracy: 0.9205
Epoch 84/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.2431 - accuracy: 0.9108
Epoch 85/100
415/415 [==============================] - 4s 8ms/sample - loss: 0.2185 - accuracy: 0.9277
Epoch 86/100
415/415 [==============================] - 3s 8ms/sample - loss: 0.2025 - accuracy: 0.9349
Epoch 87/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.2370 - accuracy: 0.9157
Epoch 88/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.1893 - accuracy: 0.9349
Epoch 89/100
415/415 [==============================] - 3s 8ms/sample - loss: 0.1856 - accuracy: 0.9494
Epoch 90/100
415/415 [==============================] - 3s 8ms/sample - loss: 0.1721 - accuracy: 0.9398
Epoch 91/100
415/415 [==============================] - 4s 8ms/sample - loss: 0.1760 - accuracy: 0.9446
Epoch 92/100
415/415 [==============================] - 4s 9ms/sample - loss: 0.1749 - accuracy: 0.9422
Epoch 93/100
415/415 [==============================] - 3s 8ms/sample - loss: 0.1717 - accuracy: 0.9398
Epoch 94/100
415/415 [==============================] - 3s 8ms/sample - loss: 0.1391 - accuracy: 0.9542
Epoch 95/100
415/415 [==============================] - 3s 8ms/sample - loss: 0.1625 - accuracy: 0.9446
Epoch 96/100
415/415 [==============================] - 3s 8ms/sample - loss: 0.1634 - accuracy: 0.9494
Epoch 97/100
415/415 [==============================] - 4s 8ms/sample - loss: 0.1861 - accuracy: 0.9205
Epoch 98/100
415/415 [==============================] - 3s 8ms/sample - loss: 0.1363 - accuracy: 0.9663
Epoch 99/100
415/415 [==============================] - 3s 8ms/sample - loss: 0.1230 - accuracy: 0.9590
Epoch 100/100
415/415 [==============================] - 3s 8ms/sample - loss: 0.1265 - accuracy: 0.9639
139/139 [==============================] - 0s 3ms/sample - loss: 1.2942 - accuracy: 0.5827
Test Loss:  1.2942173931238463
Test Accuracy: 0.5827338
```
かなり低い

## 精度向上

精度向上アイデア
1. 画像を増やす
2. ハイパーパラメーター・アルゴリズム
3. モデルを見直す（層、セルの数）

#### 1.回転/反転
・一つのデータを5度づつ回転、または反転させて別画像として認識させる

## 画像の推定
ここからは作成したモデルに実際に画像を判定させることを行っていく。
・コマンドラインから、反対させたい画像を指定して画像を判定させる
・そのために、既存モデルをロードする
・そして推定を行う


- animal-aiフォルダ直下にpredict.pyというファイルを作成
- 以下のコードを記載して、セーブ
- ネットからなんかしら（今回は猪）の写真をDLしてきて、モデルに読み込ませるように引数付きでコマンドラインからpredict.pyを呼び出す

```terminal
# モデルを呼び出すときのコード
$ python predict.py pic1_boar.jpg
```

```python
import tensorflow as tf
import sys
from tensorflow.keras.models import Sequential,load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Activation, Dropout, Flatten, Dense
from tensorflow.python.keras.utils import np_utils
import numpy as np
from PIL import Image
from sklearn import model_selection

classes = ["monkey", "boar", "crow"]
num_classes = len(classes)
image_size = 50

def build_model():
    model = Sequential()
    model.add(Conv2D(32, (3,3), padding='same', input_shape=(50,50,3)))
    model.add(Activation('relu'))
    model.add(Conv2D(32,(3,3)))
    model.add(Activation('relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    model.add(Conv2D(64,(3,3),padding='same'))
    model.add(Activation('relu'))
    model.add(Conv2D(64,(3,3)))
    model.add(Activation('relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    model.add(Flatten())
    model.add(Dense(512))
    model.add(Activation('relu'))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes))
    model.add(Activation('softmax'))

    # opt = tf.keras.optimizers.RMSprop(lr=0.0001, decay=1e-6) # import tensorflowしないと使えなかった
    opt = tf.keras.optimizers.Adam()

    model.compile(loss='categorical_crossentropy',
                optimizer=opt,
                metrics=['accuracy'])

    # モデルのロード
    # model = tf.keras.models('./animal_cnn_aug.h5')
    model = load_model('./animal_cnn_aug.h5')

    return model

def main():
    # python predict.py filename <- これが引数
    # filenameは２番目の引数
    # ゼロから数えると１番目
    image = Image.open(sys.argv[1])
    imaage = image.convert('RGB')
    image = image.resize((image_size, image_size))
    data = np.asarray(image)
    X = []
    X.append(data)
    X = np.array(X)
    model = build_model()

    result = model.predict([X])[0]
    predicted = result.argmax() # 一番値の大きい配列の添字を返す
    percentage = int(result[predicted] * 100)
    print("{0} ({1} %)".format(classes[predicted], percentage))

if __name__ == "__main__":
    main()
else:
    print("NOT")
```

####　結果
```terminal
(tf140) y.nakata@nakatayukinoAir animal-ai % python predict.py ~/Downloads/pic1.jpg     
2020-04-11 23:39:52.425145: I tensorflow/core/platform/cpu_feature_guard.cc:142] Your CPU supports instructions that this TensorFlow binary was not compiled to use: AVX2 FMA
2020-04-11 23:39:52.444437: I tensorflow/compiler/xla/service/service.cc:168] XLA service 0x7f8c21acd390 initialized for platform Host (this does not guarantee that XLA will be used). Devices:
2020-04-11 23:39:52.444466: I tensorflow/compiler/xla/service/service.cc:176]   StreamExecutor device (0): Host, Default Version
boar (100 %)
```

このようにboar100%と結果が返ってくる。

### モデルのアプリ化
・コマンドラインで実行していたものをネット上で使えるようにする
・DjangoやFlaskのframworkでアプリ化する
　・[Flask](https://a2c.bitbucket.io/flask/)は簡易版
　・[Django](https://docs.djangoproject.com/ja/3.0/)はログインとかできる

まず、クイックスタートでhello worldを表示させる

```python
from flask import Flask
app = Flask(__name__)

@app.route('/')
def hello_world():
    return "Hello World!"

if __name__ == '__main__':
    app.run()
```

![スクリーンショット 2020-04-12 0.07.04.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/381710/6db4de76-6c18-890e-57aa-28d0dd72f93e.png)
ローカルでの起動

### ファイルのアップロード：
https://flask.palletsprojects.com/en/1.1.x/patterns/fileuploads/
- predictfiile.pyと言うファイルを直下に作って、下記を記述
- ```python -m flask run```で起動して、[http://127.0.0.1:5000/](http://127.0.0.1:5000/)に接続するとページがみれる。
- runする前に```export FLASK_APP=hello.py`で環境変数を設定しておく。
- そこから、画像をuploadして、判定させることができる。

```python
import os
from flask import Flask, flash, request, redirect, url_for
from werkzeug.utils import secure_filename
from flask import flash
from tensorflow import keras
from tensorflow.keras.models import  Sequential, load_model
import tensorflow.keras, sys
import numpy as np
from PIL import Image

classes = ["monkey", "boar", "crow"]
num_classes = len(classes)
image_size = 50
# app.secret_key = "super secret key"

UPLOAD_FOLDER = './upload_files'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.',1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        # check if the post request has the file part
        if 'file' not in request.files:
            flash('ファイルがありません。')
            return redirect(request.url)
        file = request.files['file']
        # if user does not select file, browser also
        # submit an empty part without filename
        if file.filename == '':
            flash('ファイルがありません。')
            return redirect(request.url)
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            
            # return redirect(url_for('uploaded_file', filename=filename))

            model = load_model('./animal_cnn_aug.h5')

            image = Image.open(filepath)
            imaage = image.convert('RGB')
            image = image.resize((image_size, image_size))
            data = np.asarray(image)
            X = []
            X.append(data)
            X = np.array(X)

            result = model.predict([X])[0]
            predicted = result.argmax()
            percentage = int(result[predicted] * 100)
            
            return "ラベル： " + classes[predicted] + ", 確率： " +  str(percentage) + "%"


    return '''
    <!doctype html>
    <html><head><title>ファイルをアップロードして判定</title></head>
    <body>
    <h1>ファイルのアップデート</h1>
    <form method=post enctype=multipart/form-data>
      <input type=file name=file>
      <input type=submit value=Upload>
    </form>
    '''

from flask import send_from_directory

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'],
                               filename)
```

### iOSアプリ化して、スマホから利用できるようにする

公式doc:
https://github.com/apple/coremltools

- `$ conda create -n tf15`で仮想環境を新しく作成する
- `$ conda info -e`で仮想環境が作成されたかを確認できる
- appleがサポートしているcoremlをインストール`$ pip install coremltools`
