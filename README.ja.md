# SEAMOON（シームーン）

**ブラウザだけで、実物大の地球を歩き、走り、潜り、そのまま月まで飛んでいけるシミュレーター。**

🚀 **[今すぐ遊ぶ → https://ahinore.github.io/seamoon/](https://ahinore.github.io/seamoon/)**（インストール不要・PC / スマホ対応・読み込みは約 2658 KB）

✨ **[高画質モードで遊ぶ → https://ahinore.github.io/seamoon/?gpu=1&quality=high](https://ahinore.github.io/seamoon/?gpu=1&quality=high)**（PCでは何も付けなくてもこの設定です。近くの葉・草・花をガウシアンスプラッティングで、幹を不透明な楕円スプラットで、石・流木・サンゴを縁が互いに溶け合うスプラットで描きます。WebGPU対応のブラウザと、性能の高いPC向け。WebGPUが使えない場合は通常の描画になります）

[![SEAMOON 紹介動画（音なし・早回し）](docs/seamoon-promo.webp)](https://ahinore.github.io/seamoon/seamoon-promo.mp4)

**[▶ 紹介動画を見る（1分12秒・1080p・音楽つき）](https://ahinore.github.io/seamoon/seamoon-promo.mp4)** ・ [月への全自動飛行の動画（40秒）](docs/seamoon-demo.mp4) ・ [English README](README.md)

SEAMOON の世界は、地球の街角から 384,400 km 先の月面都市まで、ひとつながりの実物大の空間です。途中に読み込み画面も場面の切り替えもありません。町も、人も、森も、海も、宇宙ステーションも、すべてプログラムがその場で作り出しています。画像や3Dモデルのファイルは1つも使っていません。

| ![](docs/shot-city.jpg) | ![](docs/shot-night.jpg) | ![](docs/shot-desert.jpg) |
|:---:|:---:|:---:|
| 人が暮らす大都市 | 日が暮れるとネオンが灯る | 文化のちがう都市 |
| ![](docs/shot-canyon.jpg) | ![](docs/shot-falls.jpg) | ![](docs/shot-reef.jpg) |
| 大渓谷 | 大瀑布と宇宙船 | サンゴ礁 |
| ![](docs/shot-terminal.jpg) | ![](docs/shot-hall.jpg) | ![](docs/shot-moon.jpg) |
| 軌道ターミナル | ガラス屋根の港 | 月面都市と地球 |
| ![](docs/shot-river.jpg) | ![](docs/shot-storm.jpg) | ![](docs/shot-snow.jpg) |
| 丸石の河原 | 嵐の海 | 雪の峰 |

### できること

- **歩く**：大都市から村まで、住民が通勤し、買い物をし、家へ帰る町を歩けます。店や会社、駅の中へも入れて、バスや電車にも乗れます。
- **乗る**：車・飛行機・船・潜水艦・宇宙船の5種類。呼べば近くへ来て、走りながら、飛びながら別の乗り物に変形します。
- **見る**：砂漠・熱帯雨林・氷河・サンゴ礁・深海など28種類の環境と、大渓谷や大瀑布、リアス海岸、大河の密林、氷山の海を含む47の名所。動物は60種類います。
- **宇宙へ行く**：52の宇宙ステーション、26の月面都市、12の人工衛星、小惑星帯と彗星。どこへでも、一覧から選べば途切れずに飛んでいきます。地球の宇宙港からは、旅客船に乗って行くこともできます。
- **遺跡を探す**：地球と月のあちこちに、ピラミッドや巨大な顔の岩、門、機械など、正体不明の文明の遺跡があります。月では車が月面探査車に変わります。

### はじめの一歩

1. [ページを開く](https://ahinore.github.io/seamoon/)と、地球の空の上から始まります。`W` `A` `S` `D` で動き、クリックすると見回せます。
2. **行き先**（`J`）で都市・自然・月面都市・宇宙ステーションを選ぶと、そこまで飛んでいきます。
3. 上のボタン（`1`〜`7`）で、歩く・車・飛行機・船・潜水艦・宇宙船に切り替えます。
4. ほかの機能は **メニュー**（`Tab`）にそろっています。

---

## 詳しい特徴

- **実スケールのシームレス座標系。** 地球半径 `6,371 km`、月半径 `1,737 km`、実際の月軌道 `384,400 km` を単一の倍精度フローティング・オリジン（Rust 側 `f64` 物理＆LOD、GPU 側カメラ相対 `f32`）で表現。`EXT_clip_control` 反転Z（iOS Safari では自動ダイナミック Forward-Z フォールバック）により、地表の建物内から宇宙 40 万 km までジッターなしで描画します。
- **超軽量・高速な Rust + WASM + Raw WebGL2 エンジン（実転送合計 約 2658 KB）。** 地球・月面・都市・道路・車両物理・四分木 LOD エンジン（`seamoon-core`）、Raw WebGL2 レンダラー（`seamoon-web`）、軽量 TypeScript シェルを **わずか8ファイル（gzip 転送 約 `2705 KB`／展開後 約 `8272 KB`）** に集約。外部テクスチャ・3Dモデル・CDN 依存は一切ありません。
- **モダン HDR WebGL2 描画パイプライン。** `R11F_G11F_B10F` 32-bit HDR FBO、天体固定 3 カスケード・シャドウマップと遠くの木専用の影地図（地球・公転中の月双方でテクセルスナップ対応）、0.25 秒先読み付き CDLOD 連続頂点モーフ＆フレーム時間ガバナー、Karis 加重 HDR ブルーム、8 位相 Halton FSR2 風 TAA、Filmic AgX トーンマップ、FSR RCAS シャープニングを搭載しています。
- **人が暮らす町：立地 → 名前と規模 → 2次元都市計画 → 建物 → 住民。**
  - **立地・規模・名前（`settlement.rs`）**：町の場所は地形だけから先に決まり、自動で名前が付きます。平らで広く水に近い住みやすい土地ほど大きくなり、大都市・中都市・小都市・村の規模から人口・面積・建物数が決まります。
  - **2次元都市計画（`city_plan.rs`）**：建物より先に、地形に沿って市街地の広がり、商業・住宅・工業・公園の区分け、道路、鉄道と駅、敷地を1枚の地図に描きます。建物は人口分の住居と職場がそろうまで建ち、同じ地図を遠景の街並み・夜景・地表マップにも使います。
  - **住民シミュレーション（`town_life.rs`）**：住民はそれぞれ自宅と勤め先を持ち、徒歩・車・電車で通勤して家に帰ります。車は車線・信号・車間を守り、駐車場の区画に止めます。互いに避け、右左折や出入りでは譲り合います。同時に計算するのは最大9,000人で、町の人口を代表します。服装・髪型・体格は人ごとに違い、歩行者同士もよけて歩きます。隣町へ通勤・外出する人もいます。1時間は実時間の150秒です。
  - **さまざまな形の都市（`town_shape.rs`）**：川沿いに細長い町、海岸に沿う町、谷に枝分かれする町など、市街地の輪郭は町ごとに変わります。いくつもの市街が連なって巨大都市になる場所もあります。
  - **地域ごとの建築文化（`regional.rs`）**：東方・砂漠・階段状神殿・北方・南方・西方・サバンナ・大洋の8つの文化圏があり、塔や屋根の形、壁と屋根の色、ネオンの配色、都市名の響きが変わります。
  - **文化圏ごとの言葉と文字（`languages.rs` / `signs.rs`）**：看板は東方では日本語、西方では英語、残り6つの文化圏ではこの世界のために作った独自の言語と文字で書かれます。同じ業種は同じ文化圏ならどの町でも同じ単語で、業種の絵文字の看板もあります。
  - **建物の中の暮らし（`interior.rs` / `indoors.rs`）**：オフィス・銀行・食料品店・衣料品店・飲食店・カフェ・書店・美容室・酒場・ゲームセンター・ジム・診療所・学校・ホテル・画廊・市場・住宅・集合住宅・工場・倉庫の20種類があり、業種ごとに複数の間取りと内装があります。住民は道から途切れずに玄関の自動ドアを通って入り、机で仕事をし、棚を見て回ってレジで支払い、食事や調理、機械の操作をして、また道へ歩いて出ていきます。上の階にも別のテナントが入り、階段かエレベーター（`O`）で上がれます。
  - **農業・畜産・漁業（`rural.rs`）**：土地の条件に合わせ、町の周りに水田・畑・果樹園・農家・牧場、海辺に漁港ができ、納屋・サイロ・市場などの建物、牛、漁船、そこで働く人が現れます。
  - **海辺の施設（`seaside.rs`）**：海沿いの町には、コンテナ港・石油コンビナート・海水浴場のあるリゾート・観覧車と水族館の海浜公園ができ、働く人や観光客がいます。どれも近くの町から道路でつながり、地形が許せば鉄道の駅もできます。
  - **都市間の交通**：都市は幹線道路か鉄道で隣の町とつながります。踏切では道路と線路が必ず直角に交わります。
  - **有機的道路網＆高架橋（`road_net.rs`）**：都市計画どおりの市街道路、都市間 4 車線高速道路、河川を跨ぐコンクリート・アーチ高架橋と橋脚、3〜6 差路およびロータリー交差点プレハブ（横断歩道・縁石付き）をプロシージャル生成。
  - **3 段階シームレス建築 LOD＆中に入れる高精細ビル（`voxel_city.rs` / `hero_building.rs`）**：地域・緯度経度・標高に応じた 6 地域の建築様式 × 12 種類のボクセル建築アーキタイプを IGN ディザで滑らかに切り替え、近距離では**中に入れる高精細 3D ヒーロー建物**（内装・階段・家具・透過ガラス、および斜面の地形に確実に接地する石段スロープ入口付き）へ昇格します。
  - **街の小物＆夜間動的ライティング（`furniture.rs` / `gpu_items.rs` / `CityLightUBO`）**：信号機・街灯・標識・ガードレール・電柱と電線・バス停・自販機・ポスト・自転車・花壇・生垣・柵・物置・室外機・屋上の給水塔やソーラーパネル・公園の遊具や東屋など約40種類を、土地の使い方に合わせて置きます。形は1種類につき1つだけ持ち、種類ごとに1回のインスタンス描画でまとめて描きます。夕方〜夜間はカメラ近傍の街灯・ネオン光源を合わせて最大 16 灯 `CityLightUBO` へ動的転送し、道路・歩道・建物低層壁・地表をリアルタイムに照らします（昼間は負荷ゼロ）。
- **サイバーパンクな巨大都市（`neon_city.rs`）。** 大都市の中心部には高層塔が密集し、建物の用途に合わせた看板（ネオン管・電飾箱・木の板・のれん・電球文字など。`signs.rs`）・大型ビジョン・空中回廊・垂れ下がるケーブル・裏路地・ネオンを映す濡れた路面が生成されます。都市は直径約2.5 kmの島状にまとまり、都心と、環状高架沿いの3つの副都心に高層群がそびえます。走行できる多層の高架道路（`skyway.rs`：環状線＋高さの違う2本の横断線）、歩行者デッキと歩道橋、塔の空中庭園が上下に重なります。
- **形から作り込んだ人・動物・建物（`skin.rs` ほか）。** 写真も3Dモデルのファイルも使わず、すべて計算で形を作っています。近くは細かく、離れるほど軽い形に切り替わります。
  - **人物（`figure.rs`）**：骨格と肉付きから作った体に、顔・髪・服・帽子・鞄が付きます。膝や肘が曲がり、低いほうの足が地面に着いて歩きます。
  - **動物（`creature.rs` / `critter.rs`）**：60種類それぞれの骨格の寸法から体を作り、毛・羽・うろこ・模様を描きます。
  - **街（`town_shaders.rs` / `monuments.rs` / `works.rs` ほか）**：れんが・石・漆喰・瓦の壁、奥に部屋の見える窓、文化圏ごとの大きな建物（五重塔・ドームのモスク・階段ピラミッド・大聖堂など）、競技場や観覧車、発電所、駅、酒場の横丁、商店街があります。
  - **乗り物（`vehicle_body.rs` / `craft_mesh.rs` ほか）**：曲面の車体の車・バス・トラックと、丸窓・外板の継ぎ目・噴射口まである船・潜水艦・宇宙船です。
  - **植物と岩（`wild_fine.rs`）**：近くの低木は葉の一枚ずつ、サボテンはひだと棘まであり、岩と樹皮には細かい凹凸が見えます。
- **波打ち際のある海。** 沖のうねりが浅瀬で立ち上がって砕け、泡と寄せ波が砂浜を濡らします。
- **場所ごとに違う地球の自然（`biome.rs` / `wild.rs` / `fauna.rs` / `nature.rs`）。** 気温・湿り気・標高・地形から28種類の環境が決まり、植物・動物・地面・天気が変わります。山では森・背の低い木・低木・花の草地・石だけの地面・雪と、高さで植生が移ります。世界は4つの地域に分かれ、シマウマとバオバブ、サボテンとバイソン、パンダとヤク、走る鳥など、すむ生き物が違います。
  - **環境**：砂丘・赤い荒野・塩の平原・オアシス、熱帯雨林・サバンナ・草原・ステップ・温帯林・竹林・桜・紅葉・タイガ、湿地・マングローブ・湖・海岸、高山・火山・氷河・ツンドラ・流氷、サンゴ礁・海草・ケルプの森・砂底・深海・熱水噴出孔。
  - **生き物**：植物・岩・サンゴなど63種類と、動物60種類（ゾウやペンギンから、魚の群れ、ザトウクジラ、深海のアンコウまで）。群れで歩き、泳ぎ、飛びます。
  - **天気と空**：雨・雪・砂嵐・霧・雷・虹・オーロラ・花びら・落ち葉・ホタル、火山の噴煙と溶岩。環境に合わせて変わり、メニューの「天気」で選ぶこともできます。宇宙から見える雲の下では、近づいても同じ雲が広がり、厚い所では雨や雪が降ります。
  - **自然の名所（`sights.rs`）**：行き先の「自然」から47か所へ飛べます。海の中の名所では、着いたあとそのまま潜ります。
  - **大渓谷と大瀑布（`wonders.rs`）**：長さ約40 kmの段々の大渓谷と、幅1 km・落差95 mの馬蹄形の滝が各地にあります。滝の上には広い川、滝つぼの先には峡谷が続きます。
  - **岩山と雪（`crest.rs` / `tread.rs`）**：高い山には枝分かれした谷が刻まれ、岩壁には地層と割れ目が見えます。雪は高さ・緯度・傾きに合わせて積もり、歩けば足跡、車なら轍が、雪や砂浜に残ります。
  - **谷を下る川（`rivers.rs`）**：川は尾根のすその低い所を選んで、湧き口から海へ下ります。両岸には石と流木の転がる河原が広がります。
  - **入り組んだ海岸（`coasts.rs`）**：リアス海岸、フィヨルド、石灰岩の島が並ぶ多島海が、合わせて36か所にあります。
  - **大河の密林（`basin.rs`）**：幅約1 kmの茶色い大河がうねる平らな盆地に、すき間のない密林が広がり、昔の川筋が三日月湖として残っています。
- **離着陸できる宇宙ステーションと月面都市（`sky_harbour.rs` / `structures.rs` / `moon_city.rs`）。** 地球軌道・月への途中・月軌道に 52 基をプロシージャル配置。どれも「星の海の港」で、ガラス屋根の下に滑走路・運河・係留された船・家並みが続きます。くらげ・オウムガイ・灯台と錨・帆船・珊瑚・浮島・睡蓮・水車・三日月など 12 種類の形があり、航路ブイに沿って飛び込み、着陸・再離陸できます。月面には 26 の都市があり、クレーター都市・ドーム都市・縦穴都市・採掘都市・宇宙港の 5 種類です。
- **人工衛星（`satellites.rs`）。** 通信・地球観測・航法衛星、宇宙望遠鏡、モジュール式ステーション、太陽光発電所、燃料補給所、ロケットの残骸など11種類を実物大で配置。名前のある12基は `J` の一覧から選んで飛んで行けます。太陽電池はいつも太陽を向き、夜の地上からは空を横切る光の点として見えます。
- **宇宙で暮らす人々と旅客船（`habitat.rs` / `space_life.rs` / `spaceport.rs`）。** 月面都市と宇宙ステーションの中には、店・食堂・診療所・ジムなどの建物があり、人々が歩き、働き、ベンチで休み、店を出入りします。空気のない場所では宇宙服を着ます。地球の海沿いの16か所には宇宙港があり、旅客船が時刻どおりに発着して、地球・月・ステーションの間で人を運びます。タラップの前で `O` を押せば自分も乗れて、着いた先の港で歩いて降ります。
- **奥行きのある天の川（`galaxy.rs` / `gpu_stars.rs`）。** 銀河の腕・中心の膨らみ・赤い星雲・暗い塵を、約5万個（スマホと軽い画質では約1万7千個）のガウシアンの粒で描きます。明るい星は実際の位置と色です。
- **小惑星帯・彗星・流れ星（`bodies.rs` / `gpu_space.rs`）。** 月の軌道の外側を小惑星帯が囲み、中へ入ると無数の岩がゆっくり回っています。名前のある小惑星が5つ、尾を引く彗星が3つあり、一覧から選んで訪ねられます。彗星は地球の夜空にも見え、ときどき流れ星も流れます。本物の小惑星帯は火星の外側にありますが、この世界では行ける距離に置いています。
- **物理ベース大気・ボリューム雲・海・森林＆揺れる3D草地。** Hillaire 2020 多重散乱大気 LUT、対流の計算で育ち小さなニューラルネットで照らす積雲と高層巻雲、多オクターブ海洋波＆海中 Beer–Lambert 光学、針葉樹／広葉樹の 2 階層ブランチ森林（遠景は起動時に立体の木を撮影した画像で最大 `19 km` 先まで連続描画・PROSPECT 葉透過光対応）、1 ドローコールで風になびく 3D 草地を実装しています。
- **5種類の乗り物と変形（`craft.rs` / `hull.rs`）。** 車・飛行機・船・潜水艦・宇宙船があり、乗ったまま別の乗り物へ変形できます。
  - **呼んで乗る**：歩いているときに乗り物を選ぶと、近くへやって来て、歩み寄ってドアやはしご、タラップから乗り込みます。降りた乗り物はその場に残り、近づいて `O` でまた乗れます。
  - **船と潜水艦**：波に揺られて進み、浅瀬では止まります。潜水艦は海底すれすれまで潜れます。
  - **宇宙船**：垂直に離着陸し、そのまま宇宙や月まで飛べます。地面から離れるほど速くなります。
- **実車物理バギー（`B`）＆アポロ式 地球 ⇄ 月 全自動飛行（`P`）。**
  - **バギーモード**：舗装路・草地・砂浜・雪面でグリップが変わる Pacejka タイヤ物理、5 速 AT、サスペンションのロール／ピッチ、`Space` サイドブレーキによるドリフト、アーチ高架橋の上を走ったり建物内へ進入できる 3D 当たり判定に対応。
  - **自動飛行モード**：地表・雲海を抜ける上昇 → 出発天体の全体像 → 太陽側ベジェ軌道での 384,400 km 横断＆ロール事前整列 → 明るい半分が上側になった地球／月を正面中央に見上げるアポロ式着陸の 4 段階を自動実行。
- **高精細な月面レゴリス＆多スケール・クレーター。** 地球から見える巨大盆地〜中規模クレーターから、着陸時の 5 オクターブ月面レゴリス粒子（`64 m` → `0.25 m`）と 3 オクターブ周期ボロノイ小クレーター（`256 m` / `32 m` / `6.4 m`）まで継ぎ目なく接続し、Hapke / Lommel–Seeliger 反射で描画します。
- **月の岩と起伏（`moon.rs` / `wild.rs`）。** 直径十数mの小さなクレーターやうねりがあり、若いクレーターの縁には砕けた岩が厚く散らばります。
- **月面探査車（`vehicle.rs`）。** 月では車（`3`）が六輪の探査車になります。爪のある車輪と、車体を地面へ押しつける噴射で弱い重力を補い、砂を巻き上げながらクレーターの斜面も転ばずに走れます。地図には周りの月面がそのまま映ります。 大きな岩に当たると、自分で向きを変えてよけます。
- **超文明の遺跡（`ruins.rs` / `finds.rs`）。** 地球と月に15種類が散らばり、それぞれ名前が付いています。中に部屋のある階段ピラミッド、黒いピラミッド、顔の形の岩、石の頭の列、環状列石、黒い石板、螺旋の塔、迷宮、眠る機械、巨大な手、光る地上絵、浮遊石、結晶の森、列柱神殿（海に沈んだものもあります）、門があります。
  - **探し方**：まだ訪れていない遺跡は画面と地図に `？` で示され、`I` で次の遺跡へ飛べます。近づくと「発見」になり、ページを閉じても記録が残ります。
  - **門**：歩いて近づき `O` を押すと、別の門へ抜けます。月から地球へ出ることもあります。
- **すべて計算で作る効果音と音楽（`web/sound/`）。** 録音は1つも使いません。風・雨・波・滝・虫の声、足元の素材で変わる足音、踏切や電車、乗り物ごとの音、動物の鳴き声が、場所と距離に合わせて聞こえます。建物の中や水中ではこもり、真空の宇宙や月面では外の音が消えます。音楽は、自然・街・海の中・宇宙・月面の場所と昼夜、街の文化圏に合わせて、その場で静かに作曲されます。曲の合間には、環境音だけの時間があります。
- **PC・スマホ（iPhone / Android）両対応。** フリー飛行（高度 `25 km` 以上の宇宙空間では自動水平 OFF の 6-DOF）、徒歩（`R`）と5種類の乗り物（`1`〜`7`）、**高度連動で半径 `10 km`〜`1,800 km` に自動縮小表示する 2D 地表・都市マップ**／宇宙マップ（`M`）、スマホ向けデュアルサム・タッチ UI を搭載しています。

### ブラウザ読み込みサイズ（実測値）

地球〜月系の実物大 3D 空間・大気・雲・海・森・草地・2D/3D 都市・道路網・中に入れる高精細建物・街灯／夜景ライト・月面クレーターまですべて実行時にプロシージャル生成するため、ブラウザがダウンロードするのは **約 `2658 KB`** のみです（PCの既定のWebGPU版では2ファイル増えます）。

| ファイル | 実転送サイズ（gzip） | 展開後サイズ（非圧縮） |
|---|---:|---:|
| `index.html`（HTML + CSS） | `4.71 KB` | `16.68 KB` |
| `assets/index-*.js` + `seamoon_web-*.js`（UI・入力・2Dマップ） | `36.84 KB` | `107.12 KB` |
| `assets/worker-*.js`（バックグラウンド生成） | `6.08 KB` | `19.49 KB` |
| `assets/bankWorker-*.js`（効果音・楽器の合成） | `9.37 KB` | `23.73 KB` |
| `assets/gl-*.js` + `splat-*.js`（WebGPU版だけが読み込む） | `51.03 KB` | `159.29 KB` |
| `assets/seamoon_web_bg-*.wasm`（Rust プロシージャル生成・物理・LOD・WebGL2 エンジン＋全シェーダー） | `2598.10 KB` | `7945.18 KB` |
| **合計（外部テクスチャ・モデル・CDN なし）** | **約 `2705 KB`（`2.64 MB`）** | **約 `8272 KB`（`8.08 MB`）** |

---

## 操作方法

### PC（キーボード＆マウス）

| 操作 | 機能 |
|---|---|
| キャンバスをクリック | マウス視点の取得／解放（`Esc` で解放） |
| `W` `A` `S` `D` / 矢印キー | 移動／ロール＆ピッチ（クルーズ）／アクセル・ブレーキ後退・ステア（バギー）／前進・後退と舵（船・潜水艦）／推力と旋回（宇宙船） |
| `E` / `Q` | 局所真上方向への上昇／下降（飛行中・宇宙船）／浮上・潜航（潜水艦） |
| `Space` | 上昇（飛行中）／**サイドブレーキ・ドリフト**（バギー中）／ジャンプ（徒歩。約1.6 mの段差まで越えられます）／止まる（船・潜水艦・宇宙船） |
| `1`〜`7` | 上のボタンの切替（空・歩く・車・飛行機・船・潜水艦・宇宙船）。徒歩なら乗り物を呼んで乗り、乗り物の中なら変形する |
| `O` | 徒歩で、残してきた自分の乗り物や、車・バス・トラック・電車に乗る／座る／降りる。建物や縦穴都市のエレベーターの前では階を選び、宇宙港のタラップの前では旅客船に乗る。遺跡の門の前では門をくぐる |
| `Z` / `X` | ロール左／右回転（宇宙空間 6-DOF） |
| `Shift` / マウスホイール | 加速・ターボ（バギー）／速度倍率の調整 |
| `Tab` | **メニュー**を開く／閉じる（下の機能はすべてメニューのボタンからも使えます） |
| `J` | **行き先の一覧**（地球の都市・自然・遺跡・月面都市・宇宙ステーション・地球の宇宙港・小惑星・彗星）を開く。選ぶとそこまで途切れずに飛びます（都市間は7〜15秒、地球と月の間などは長くて35秒ほど） |
| `R` | **徒歩モード**切替（乗り物からは止まって降りる） |
| `F` / `G` | 視点の切替（後ろから／本人の目）／対になる乗り物への変形（車と飛行機、船と潜水艦など） |
| 後ろからの視点でマウスホイール / `,` / `.` | カメラの距離を変える（メニューの「後ろからの距離」でも選べます。縦長の画面では自動で少し離れます） |
| `P` | **地球 ⇄ 月 自動飛行**の開始／解除 |
| `C` | **クルーズ飛行モード**切替 |
| `B` | **地表バギーモード**切替 |
| `N` | 次の**宇宙ステーション**へ飛ぶ |
| `K` | 次の**月面都市**へ飛ぶ |
| `U` | まだ訪れていない、最も近い**サイバーパンク都市**へ飛んでいく |
| `I` | まだ訪れていない、最も近い**遺跡**へ飛んでいく |
| `L` | **自動水平化**の ON/OFF（高度 `25 km` 以上の宇宙空間では自動 OFF） |
| `T` / `[` `]` | 時間帯サイクル／太陽高度の調整 |
| `V` | 画質プリセット切替（`Fast` / `Balanced` / `High`） |
| `Y` | 音のオン／オフ（効果音と音楽の音量はメニューの「音」） |
| `M` | 地図の切替：小さい地図 → 町名入りの大きい地図 → 非表示（宇宙では地球–月マップ） |
| `H` | 詳細 HUD テレメトリ表示切替 |

### スマートフォン（iPhone / Android）

- **左親指バーチャルスティック**：移動／操縦
- **画面右側ドラッグ**：滑らかなカメラ視点操作
- **2本指でつまむ・広げる**：後ろからの視点でカメラの距離を変える
- **右下ボタン**：モードに合わせて `上昇`・`下降`・`加速`、徒歩では `ジャンプ`・`走る` など
- **上のボタン**：`メニュー`（移動・乗り物・見え方の全機能）、`行き先`（都市・自然・遺跡・月面都市・宇宙ステーションの一覧）、`空`・`歩く`・`車`・`飛行機`・`船`・`潜水艦`・`宇宙船` の切替

---

## URL パラメータ

| パラメータ | 動作 |
|---|---|
| （なし） | 地球の地表から月を見上げる位置でスタート |
| `?mode=voyage` | 起動直後に地球 → 月の自動飛行を開始 |
| `?mode=cruise` | クルーズ飛行モードで開始 |
| `?mode=buggy` | 地表バギーモードで開始 |
| `?mode=ship` / `?mode=sub` / `?mode=space` | 船・潜水艦・宇宙船で開始（船と潜水艦は海の近くを `lat` / `lon` で指定） |
| `?mode=walk` | 徒歩モードで開始（空中なら落下して着地） |
| `?markers=1` | 宇宙ステーション・月面都市・遺跡のマーカーを表示して開始（初期設定は非表示。メニューの「見え方」→「施設・遺跡のマーカー」でも切り替えられ、次回も覚えています） |
| `?details=1` | 詳しい数値を表示して開始 |
| `?quality=high` | 画質を指定して開く（`low` 軽い・`standard` 標準・`high` 高い。既定はPCが `high`、スマホとWebGPUの使えないPCは軽くなります） |
| `?grass=near` | 草を近くだけに描く（`?gpu=1` の高画質で軽くしたいとき） |
| `?fps=30` / `?fps=60` | 毎秒30コマにそろえて始める／30コマに落とさない（スマホの既定は自動。遅いと、まず遠くの細部を減らし、それでも足りなければ30コマにそろえます） |
| `?gpu=1` / `?gpu=0` | WebGPUで描く（PCの既定）／WebGL2で描く（スマホの既定）。WebGPUでは、近くの葉・草・花・海藻がガウシアンスプラッティング（学習なし、自前の形状から生成）に、幹が不透明な楕円スプラット、石・流木・サンゴが縁の溶け合うスプラットになります（画質「軽い」を除く）。`&splat=hard` で、すべて縁の硬い楕円に戻せます。`?gpu=1&quality=high` のように組み合わせられます |
| `?moon=1` | 明るい月面（地球が正面中央に見える位置）から直接スタート |
| `?station=0` | 宇宙ステーションの手前から開始（`0` は軌道ターミナル、`0`〜`51`。`&mode=cruise` で飛行機に搭乗） |
| `?mooncity=0` | 月面都市の上空から開始（`0`〜`25`） |
| `?city=1` | 最寄りのサイバーパンク都市の手前から開始（`lat` / `lon` と併用可） |
| `?lat=44.365&lon=-120.595&alt=350` | 地球上の指定緯度・経度・高度（m）へスポーン（高度を負にすると海中。`&hdg=`・`&pitch=` も指定可） |
| `?sunElev=-16` | 初期の太陽高度（度）を指定（負値で夜間都市を確認可能） |
| `?wx=2` | 天気を指定（`0` おまかせ、`1` 晴れ、`2` 雨、`3` 雪、`4` 砂嵐、`5` 霧） |
| `?sea=old` / `?river=old` / `?tree=old` / `?cloud=old` / `?stars=old` | 新しい波／川・滝・岸の水の計算／育つ木／対流で育つ雲／ガウシアンの天の川を切り、以前の表示や負荷と比べる |
| `?people=old` / `?animals=old` / `?plants=old` / `?town=old` | 人物／動物／近くの植物と岩／建物・街の光・乗り物を、作り込む前の形に戻して比べる |
| `?cloud=sum` | 雲の光をニューラルネットではなく従来の式で計算する |
| `?touch=1` / `?touch=0` | スマホ用タッチ UI の強制 ON / OFF |
| `?revz=0` | Forward-Z パスを強制（iOS Safari フォールバック検証用） |
| `?profile=0` | ローカル環境向けフレーム・プロファイラの無効化 |

---

## アーキテクチャ

| パス | 役割 |
|---|---|
| `crates/seamoon-core/src/math.rs` | `f64`/`f32` ベクトル・クォータニオン・カメラ基底・反転Z / Forward-Z 投影 |
| `crates/seamoon-core/src/noise.rs` | 決定論的 3D FBM・リッジドノイズ |
| `crates/seamoon-core/src/terrain.rs` | 地球の標高・バイオーム・渓谷・斜面対応河川・森林＆都市マスク |
| `crates/seamoon-core/src/biome.rs` / `trees.rs` | 28種類の環境の決め方と、環境ごとの木 |
| `crates/seamoon-core/src/wild_mesh.rs` | 植物・岩・サンゴ63種類と動物60種類の形 |
| `crates/seamoon-core/src/wild.rs` / `fauna.rs` | 植物や岩の置き場所／動物の群れと動き |
| `crates/seamoon-core/src/sights.rs` | 自然の名所47か所 |
| `crates/seamoon-core/src/rivers.rs` / `crates/seamoon-web/src/gpu_river.rs` | 川筋・流れの向きと速さ・岩／カメラの周りの川と岸の浅水計算 |
| `crates/seamoon-core/src/tree_growth.rs` / `sway.rs` / `crates/seamoon-web/src/gpu_trees.rs` | 木の育ち方／風への揺れ方／葉と樹皮の絵と木の描画 |
| `crates/seamoon-core/src/splats.rs` / `splat.html` / `web/splat.ts` / `web/splat.wgsl` | スプラットの森の試作：木から粒を作る／WebGPUのページと描画（本編とは別） |
| `gpu_splats.rs` / `web/gpu/forest.ts` / `web/gpu/forest.wgsl` | WebGPU版の粒の森：並べる木・下草・低木を選ぶ／GPUへ渡す／粒と木もれ日を描く。葉や草の粒は濃さがガウス関数で薄れ、濃さに応じた確率で画素を取り、数フレームを重ねて半透明になる（`?gpu=1&tree=mesh` で三角形に戻す） |
| `web/gpu/gl.ts` / `web/gpu/translate.ts` | WebGPU版の描画（PCの既定）：描画コードが使うWebGL2の命令をWebGPUで実行する層／GLSLをWGSLへ変える変換器 |
| `web/start.ts` | 読み込みの進み具合の表示、シェーダーの同時コンパイル（`?ahead=0` で切る） |
| `crates/seamoon-core/src/convection.rs` / `crates/seamoon-web/src/gpu_clouds.rs` / `cloud_shaders.rs` | 雲を作る空気の対流／雲の描画の手順／雲のシェーダー |
| `crates/seamoon-core/examples/cloud_light.rs` / `src/cloud_net.rs` | 雲の光の正解を求めて小さなネットに学ばせる道具／その重み |
| `crates/seamoon-core/src/wind.rs` / `crates/seamoon-web/src/gpu_sea.rs` | 風の強さと向き／波を合成するGPUのFFT |
| `crates/seamoon-core/src/crest.rs` | 高い山の尾根と、枝分かれする谷 |
| `crates/seamoon-core/src/tread.rs` / `crates/seamoon-web/src/gpu_tread.rs` | 雪と砂に残る足跡と轍の記録／地面のシェーダーへの受け渡し |
| `crates/seamoon-core/src/galaxy.rs` / `crates/seamoon-web/src/gpu_stars.rs` | 天の川を作る粒の配置／夜空の描画 |
| `crates/seamoon-core/src/wonders.rs` / `crates/seamoon-web/src/falls.rs` | 大渓谷と大瀑布の地形／落ちる水の描画 |
| `crates/seamoon-core/src/coasts.rs` / `basin.rs` | リアス海岸・フィヨルド・多島海／大河の密林の地形 |
| `crates/seamoon-core/src/splat_things.rs` | 石・流木・サンゴ・海藻・月の岩などを粒（スプラット）で作る（WebGPU版で使用） |
| `crates/seamoon-core/src/craft.rs` / `hull.rs` | 乗り物の呼び出し・乗り降り・変形／船・潜水艦・宇宙船の動き |
| `crates/seamoon-core/src/craft_mesh.rs` / `waves.rs` | 船・潜水艦・宇宙船・旅客船・月面探査車の形／船を揺らす波（描画と同じ波） |
| `crates/seamoon-core/src/skin.rs` / `figure.rs` | 距離関数から表面を作る道具／人物の体・顔・髪・服 |
| `crates/seamoon-core/src/creature.rs` / `critter.rs` | 四つ足の動物／鳥・海の生き物・は虫類などの体 |
| `crates/seamoon-web/src/figure_shaders.rs` / `creature_shaders.rs` / `critter_shaders.rs` | 人物と動物の動きと、肌・布・毛・羽・うろこの描画 |
| `crates/seamoon-core/src/wild_fine.rs` | 近くで見る植物・岩・サンゴの細かい形 |
| `crates/seamoon-web/src/gpu_wild.rs` / `grass_far.rs` / `nature.rs` | 野生の動植物の描画／遠くの草／天気・オーロラ・虹・噴煙・波しぶき |
| `crates/seamoon-core/src/moon.rs` / `moon_orbit.rs` | 月面標高・多スケールクレーター・レゴリス色・軌道傾斜角 5.14° 公転 |
| `crates/seamoon-core/src/tiles.rs` / `lod.rs` | キューブスフィア四分木 LOD（`L0..L16`）・CDLOD モーフ・垂直スカート・先読み＆キャッシュ保護 |
| `crates/seamoon-core/src/settlement.rs` | 町の立地・規模・人口・名前 |
| `crates/seamoon-core/src/city_plan.rs` | 2次元都市計画（用途地域・道路・鉄道・駅・敷地）と地図画像 |
| `crates/seamoon-core/src/town_shape.rs` | 市街地の形と、連なる巨大都市 |
| `crates/seamoon-core/src/regional.rs` | 8つの文化圏と、その塔・屋根・住宅の形 |
| `crates/seamoon-core/src/interior.rs` / `indoors.rs` | 施設ごとの家具の配置と、建物の中の人の行動 |
| `crates/seamoon-core/src/town_sheet.rs` / `town_life.rs` | シミュレーション用の道路・住居・職場データと、住民の通勤シミュレーション |
| `crates/seamoon-core/src/rail_net.rs` | 都市計画に沿った線路・駅・列車 |
| `crates/seamoon-core/src/road_bed.rs` | 道路・線路に沿った切土と盛土（地面が路面を覆わないようにする） |
| `crates/seamoon-core/src/rural.rs` | 田畑・果樹園・牧場・漁港の区画、建物、牛、漁船 |
| `crates/seamoon-core/src/seaside.rs` | 港・石油コンビナート・リゾート・海浜公園の場所選びと建物 |
| `crates/seamoon-core/src/monuments.rs` / `works.rs` / `shore.rs` / `halt.rs` / `farm.rs` / `herd.rs` | 作り込んだ記念建築／大型施設／岸壁の施設／駅／農場と漁港／牛 |
| `crates/seamoon-core/src/roofs.rs` / `alley.rs` / `mall.rs` / `room_shapes.rs` | 傾いた屋根／酒場の横丁／商店街／家具の形 |
| `crates/seamoon-core/src/vehicle_body.rs` / `far_shape.rs` / `player_body.rs` | 車・バス・トラックの車体／遠くの乗り物の軽い形／自分の車と飛行機 |
| `crates/seamoon-core/src/wheel.rs` | 転がって向きを変える、車・バス・トラックの車輪 |
| `crates/seamoon-core/src/spire_shapes.rs` | 月の火口の都市：中央の塔3種類と灯りの塔 |
| `crates/seamoon-core/src/mine_shapes.rs` | 月の採掘都市：製錬所、竪坑の塔、サイロ、原子炉、コンベヤー、掘削機、打ち上げレール |
| `crates/seamoon-web/src/town_shaders.rs` | 壁の素材、窓の奥の部屋、道路と歩道、小物の汚れと映り込み |
| `crates/seamoon-core/src/languages.rs` | 文化圏ごとの言語・文字・単語 |
| `crates/seamoon-core/src/sky_harbour.rs` | 宇宙ステーションの桟橋と形 |
| `crates/seamoon-core/src/person.rs` / `walker.rs` | 住民の見た目のバリエーション／徒歩モードの動きと当たり判定 |
| `crates/seamoon-core/src/hop.rs` | 都市・月面都市・宇宙ステーションの間の自動飛行（行き先は飛行中に先に作り、間に合わなければ上空で待つ） |
| `crates/seamoon-core/src/road_net.rs` | 有機的道路網・都市間高速道路・河川アーチ高架橋・3〜6 差路＆ロータリープレハブ・路面／建物コライダー |
| `crates/seamoon-core/src/voxel_city.rs` | 6 地域建築様式 × 12 種グリーディメッシュ・ボクセル建築アーキタイプ |
| `crates/seamoon-core/src/neon_city.rs` | 巨大都市のネオン看板・大型ビジョン・空中回廊・ケーブル |
| `crates/seamoon-core/src/signs.rs` | 業種に合わせた看板の文字・形・色 |
| `crates/seamoon-core/src/skyway.rs` | 走行可能な高架道路。環状線が2本の横断線の上を通り、連絡路でつながり、両端は市街のロータリーに接続 |
| `crates/seamoon-core/src/station.rs` | 駅前からホームまで歩いて入れる駅 |
| `crates/seamoon-core/src/cabin.rs` | 車・バス・トラック・電車の内装と乗車 |
| `crates/seamoon-core/src/jobs.rs` + `web/worker.ts` | 地形タイルと都市セルをWeb Workerで生成（使えない環境では従来どおりメインスレッド。`?workers=0` で強制） |
| `crates/seamoon-core/src/structures.rs` | 宇宙ステーション・軌道ターミナルの配置／形状／当たり判定 |
| `crates/seamoon-core/src/moon_city.rs` | 5種類の月面都市の配置と形状 |
| `crates/seamoon-core/src/spaceport.rs` | 地球の宇宙港（出発ロビー・発着場・ロケット・格納庫） |
| `crates/seamoon-core/src/habitat.rs` | 月面都市・ステーション・宇宙港の中の店や家、ベンチ、通り道 |
| `crates/seamoon-core/src/space_life.rs` | そこで暮らす人々と、旅客船の時刻表・乗り降り |
| `crates/seamoon-core/src/bodies.rs` | 小惑星帯・小惑星・彗星・流れ星 |
| `crates/seamoon-core/src/hero_building.rs` | 中に入れる全高 3D ヒーロー建物・内装・透過ガラス・斜面接地石段スロープ生成 |
| `crates/seamoon-core/src/furniture.rs` | 街の小物約40種類の形と置き場所（道路・庭・公園・屋上・空き地）＋3D 夜間光源抽出 |
| `crates/seamoon-core/src/street_props.rs` | 道路沿いの文字入り看板 |
| `crates/seamoon-web/src/gpu_items.rs` | 小物の種類ごとのインスタンス描画と影 |
| `crates/seamoon-core/src/scatter.rs` | 基準 L13 セル固定の森林・2D マップ連動都市・道路・小物生成＋広域 2D 地表マップサンプラー |
| `crates/seamoon-core/src/vehicle.rs` | Pacejka タイヤ＆サスペンション自動車物理・5 速 AT・ドリフト・高架橋／建物当たり判定 |
| `crates/seamoon-core/src/aero.rs` / `boids.rs` | 飛行機にはたらく空気の力／空を渡る鳥の群れ |
| `crates/seamoon-core/src/landmarks.rs` / `living_city.rs` | 港や工業地帯などの大きな施設の形／車・電車・人・自機の形 |
| `crates/seamoon-core/src/flight.rs` | フリー 6-DOF・クルーズ・バギー連携・4 段階アポロ式ベジェ自動飛行 |
| `crates/seamoon-web/src/shaders.rs` | 全 GLSL ES 3.00 シェーダー（地球・海・月・星空・雲・森林・草地・道路・建物・小物・夜間光源・Bloom・TAA・AgX・RCAS） |
| `crates/seamoon-web/src/atmosphere.rs` | Hillaire 2020 透過率・多重散乱・スカイビュー LUT パス |
| `crates/seamoon-web/src/shadows.rs` | 天体固定 3 カスケードと遠くの木の影地図の描画＆`ShadowUBO` |
| `crates/seamoon-web/src/gpu_tiles.rs` | キューブスフィア GPU タイル VAO/VBO キャッシュ＆退避管理 |
| `docs/` | 紹介動画と、この README の画像 |
| `crates/seamoon-web/src/gpu_scatter.rs` | 多階層インスタンシング森林・建物・道路・小物・ヒーロー統合バッチ＆近傍 16 灯 `CityLightUBO` 収集 |
| `crates/seamoon-web/src/gpu_structures.rs` | 宇宙ステーション・月面都市の GPU メッシュ管理と描画 |
| `crates/seamoon-web/src/gpu_space.rs` | 小惑星・彗星の尾・惑星・流れ星の描画 |
| `crates/seamoon-web/src/towns.rs` | 近くの町の都市計画テクスチャと住民シミュレーションの管理 |
| `crates/seamoon-web/src/tree_impostors.rs` / `dust.rs` | 遠くの木に使う絵の撮影／タイヤの砂ぼこりと煙 |
| `crates/seamoon-web/src/grass.rs` | 1 ドローコール 3D 風揺れ草地リング描画 |
| `crates/seamoon-web/src/renderer.rs` | Raw WebGL2 `FrameUBO`/`ShadowUBO`/`CityLightUBO` HDR レンダラー・ガバナー・Bloom・TAA・RCAS パイプライン |
| `web/ui.ts` | メニュー・モード切替ボタン・行き先の一覧・移動中の表示 |
| `web/sound/index.ts` / `state.ts` / `mixer.ts` | 音の開始・音量の設定／エンジンから受け取る周囲の状況／再生と残響 |
| `web/sound/ambience.ts` / `music.ts` | 環境音・動作・乗り物の効果音／その場で作る音楽 |
| `web/sound/synth.ts` / `dsp.ts` / `notes.ts` / `bankWorker.ts` | 音の素材の合成（Web Worker で必要になったものから計算） |
| `crates/seamoon-web/src/sound.rs` | 周囲で聞こえるもの（天気・水辺・車・電車・動物など）のまとめ |
| `web/main.ts` / `web/navMap.ts` | 軽量 TypeScript シェル・PC/タッチ入力・HUD・高度連動 2D 地表/宇宙マップ |

---

## ローカル開発・ビルド

必要なツール:
- **Rust**（`rustup target add wasm32-unknown-unknown`）
- **`wasm-bindgen-cli`**（`0.2.100`、`Cargo.lock` と一致するバージョン）
- **Node.js 20+**

```bash
git clone https://github.com/ahinore/seamoon.git
cd seamoon
npm install
npm run build:wasm
npm run dev
```

本番ビルド（`dist/` 出力）:

```bash
npm run build
npm run preview
```

Rust ユニットテスト実行:

```bash
cargo test -p seamoon-core --release
```

---

## 参考資料と実装箇所

「確認した範囲」には、実際に読んだところを書いています。波・水流・木は、資料のソースコードをコピーせずに書きました。それより前からある部分（大気・後処理など）は、参照した箇所の記録がなく、コード中のコメントに名前が残っているものを挙げています。

### 実装済み

| 資料 | 確認した範囲 | 実装した内容 | 場所 |
|---|---|---|---|
| [mote](https://github.com/3merillon/mote)（MIT） | READMEと設計書、シェーダーの一部、公開デモの動作 | 向きを変える先のタイルの先読み、コマ時間に合わせたタイル生成の調整 | `lod.rs`、`flight.rs`、`renderer.rs` |
| JONSWAPスペクトル、Hasselmannの方向分布 | 一般に知られた式（特定の文献は未記録） | 風速と吹送距離から波の高さと向きを決める | `waves.rs` |
| Monahan & O'Muircheartaigh の白波面積の式 | 一般に知られた式（原論文は未読） | 風速に応じた白波の量（見栄えのため約1.3倍） | `waves.rs`、`gpu_sea.rs` |
| [web-ocean](https://github.com/noniv/web-ocean)、[GodotOceanWaves](https://github.com/sebbasim/GodotOceanWaves)、[Arc Blanc](https://arxiv.org/abs/2503.03326) | 検索結果の要約 | 大きさの違う3枚のタイルをFFTで合成し、波が折り重なる場所に泡を出す構成 | `gpu_sea.rs` |
| [Chentanez & Müller 2010](https://matthias-research.github.io/pages/publications/hfFluid.pdf) | 検索結果の要約（本文は未読） | 浅水計算と粒子を組み合わせる考え方。川と岸は浅水方程式、滝は粒子 | `gpu_river.rs`、`falls.rs` |
| [Yu ら 2009](https://artis.inrialpes.fr/Publications/2009/YNBH09/) | 検索結果の要約（本文は未読） | 川の流れの場に沿ってさざ波を流す考え方 | `rivers.rs`、`shaders.rs` |
| [Runions ら 2007](https://algorithmicbotany.org/papers/colonization.egwnp2007.html) | 検索結果の要約（本文は未読） | 樹冠にまいた光の点へ枝先を伸ばして枝分かれを作る | `tree_growth.rs` |
| Rune Skovbo Johansenの侵食フィルター | 考え方のみ（コードは不使用） | 斜面の向きに沿って枝分かれする山の谷 | `crest.rs` |
| ダ・ヴィンチの枝の太さの法則 | 一般に知られた法則（特定の文献は未記録） | 先にある枝の量から枝の太さを決める | `tree_growth.rs` |
| [Habel ら 2009](https://www.cg.tuwien.ac.at/research/publications/2009/Habel_09_PGT/) | 検索結果の要約（本文は未読） | 風への応答を先に計算し、幹・枝・小枝の順に曲げる | `sway.rs`、`shaders.rs` |
| Kaimalの風の乱れのスペクトル | 一般に知られた式（特定の文献は未記録） | 木を揺らす風の強弱 | `sway.rs` |
| [mote](https://github.com/3merillon/mote)（MIT） | READMEと設計書、シェーダーの一部、公開デモの動作 | 最も手前の粒が勝つ64ビットの原子操作、256個ずつのまとまり、遠いほど先頭の一部だけを大きく描く間引き（コードは自作） | `splats.rs`、`web/splat.wgsl`、`web/gpu/forest.wgsl` |
| [StochasticSplats](https://arxiv.org/abs/2503.24366) | 考え方だけ（本文は未読） | 半透明の粒を並べ替えず、濃さに応じた確率で画素を捨てて数フレームを平均する（コードは自作） | `web/splat.wgsl`、`web/gpu/forest.wgsl` |
| Duff ら 2017（法線から2つの軸を作る式） | 一般に知られた式（本文は未読） | 粒の向きを4バイトに収める | `splats.rs`、`web/splat.wgsl`、`web/gpu/forest.wgsl` |
| [Neural Shaders, Explained With Clouds](https://charlesgrassi.dev/blog/neural-volumetric-clouds/)（Charles Grassi） | 全文 | 雲の各点に届く光だけを、パストレーサーで学ばせた13→16→16→3の小さなネットに置き換える。入力の中身・コード・重みは独自 | `cloud_light.rs`、`cloud_net.rs`、`cloud_shaders.rs` |
| [Stormscapes 2020](https://research.google/pubs/stormscapes-simulating-cloud-dynamics-in-the-now/) | 検索結果の要約（本文は未読） | 粗い格子で対流を計算して雲を育てる考え方 | `convection.rs` |
| Wrenninge ほか 2013 の多重散乱の近似 | 一般に知られた方法（原論文は未読） | 散乱を重ねるたびに弱く・ぼかして足す式。スマホと「Fast」で使用 | `cloud_shaders.rs` |
| Boussinesq近似、van Leerの移流、SOR法 | 一般に知られた方法（特定の文献は未記録） | 空気の流れ・熱と水の移動・圧力の計算 | `convection.rs` |
| [Hillaire 2020](https://sebh.github.io/publications/egsr2020.pdf) の大気 | 参照した箇所の記録なし | 透過率・多重散乱・空の色の3つの表と、遠景のかすみ | `atmosphere.rs`、`shaders.rs` |
| [AMD FidelityFX FSR](https://github.com/GPUOpen-Effects/FidelityFX-FSR)、FSR2 | 参照した箇所の記録なし | RCAS方式の鮮鋭化、過去のコマを使うアンチエイリアス | `shaders.rs`、`renderer.rs` |
| Jimenez のブルーム、Karis の重み付け、AgX | 参照した箇所の記録なし | 光のにじみと色調の変換 | `shaders.rs` |
| Wikimedia Commonsの写真（[Grimming 13](https://commons.wikimedia.org/wiki/File:Grimming_13.jpg)、[Cairn on Piz Forbesch](https://commons.wikimedia.org/wiki/File:Cairn_on_Piz_Forbesch.jpg)、[Screes](https://commons.wikimedia.org/wiki/Category:Screes)、[Alpine tundras](https://commons.wikimedia.org/wiki/Category:Alpine_tundras)） | 画面で見ただけ（画像は取り込んでいない） | 岩の薄い層と割れ目、砕けた石の地面、地衣類の色、植物が消える高さ | `shaders.rs`、`wild.rs` |
| [Markosian ら 1999](https://cs.brown.edu/~jhughes/papers/Markosian-SAC-1999/paper.pdf) | 検索結果の要約（本文は未読） | 骨組みのまわりの滑らかな面に網を沿わせて、人や動物の体を作る考え方（コードは自作） | `skin.rs` |
| [Lengyel ら 2001](https://www.hhoppe.com/fur.pdf) | 検索結果の要約（本文は未読） | 体の表面に薄い層を重ねて毛を描く考え方 | `creature_shaders.rs` |
| [van Dongen 2008 の解説記事](https://80.lv/articles/interior-mapping-rendering-real-rooms-without-geometry) | 検索結果の要約（本文は未読） | 部屋の形を置かずに、窓の奥の部屋を計算で描く考え方 | `town_shaders.rs` |
| [Material Maker](https://github.com/RodZill4/material-maker)（MIT） | READMEと一部のノード（織り、綾織り、傷、不ぞろいなれんが） | 織り目・傷・板ごとの違いを高さで作る考え方（コードは自作） | `figure_shaders.rs`、`town_shaders.rs` |
| [MaterialX](https://github.com/AcademySoftwareFoundation/MaterialX)（Apache-2.0） | `mx_microfacet_specular`・`diffuse`・`sheen` の3つのGLSL | 粗さで決まるつや(GGX)、粉っぽい面(Oren–Nayar)、布の毛羽(Estevez・Kulla)。論文の式を自作のコードで記述 | `materials.rs` |
| [Noisemaker](https://github.com/noisefactorllc/noisemaker)（MIT） | READMEと効果の一覧 | 小さな効果を重ねて質感を作る構成を参考にしただけで、取り込んだものはない | — |
| [human-muscle-rig](https://github.com/robin38n/human-muscle-rig)（コードMIT、モデルCC BY 4.0） | READMEと設計記録08・09 | 関節の角度に応じて筋肉をふくらませ、肩を鎖骨からつなげて動かす考え方（モデルは不使用、コードは自作） | `figure_shaders.rs` |
| [gait-motion-lab](https://github.com/na-bey/gait-motion-lab)（MIT） | `engine/motion.py` と MECHANICS.md ほか | ひざの角度から腰の高さを決め、かかとからつま先へ順に着く歩き方。腕の遅れと骨盤の動き（コードは自作） | `figure_shaders.rs` |
| [Google GNM](https://github.com/google/GNM)（Apache-2.0） | README | 口・あご・眉・目を別々に動かして表情を混ぜる考え方（モデルは不使用、コードは自作） | `figure_shaders.rs` |
| `lightweightvk_ai`（入手先とライセンスは未確認） | コード中のコメントに `codeGrassFS`、`codeCloudCompute`、`codeBloomCompute` の名前あり | 草のシェーダー（移植と記載）、雲の多重散乱の近似、ブルーム、草原の風 | `shaders.rs` |

詳しい計画と測定結果は [docs/graphics-plan.md](docs/graphics-plan.md) と [docs/models-plan.md](docs/models-plan.md) にあります。

---

## ライセンス

[MIT](LICENSE)

---

## 参考URL一覧

どこまで読み、何に使ったかは「[参考資料と実装箇所](#参考資料と実装箇所)」にあります。

### 実装の参考にしたもの

- **ガウシアンスプラッティング**
  - mote: <https://github.com/3merillon/mote>
  - StochasticSplats: <https://arxiv.org/abs/2503.24366>
- **波**
  - web-ocean: <https://github.com/noniv/web-ocean>
  - GodotOceanWaves: <https://github.com/sebbasim/GodotOceanWaves>
  - Arc Blanc: <https://arxiv.org/abs/2503.03326>
- **水流**
  - Chentanez & Müller 2010: <https://matthias-research.github.io/pages/publications/hfFluid.pdf>
  - Yu et al. 2009: <https://artis.inrialpes.fr/Publications/2009/YNBH09/>
- **木**
  - Runions et al. 2007: <https://algorithmicbotany.org/papers/colonization.egwnp2007.html>
  - Habel et al. 2009: <https://www.cg.tuwien.ac.at/research/publications/2009/Habel_09_PGT/>
- **雲**
  - Neural Shaders, Explained With Clouds: <https://charlesgrassi.dev/blog/neural-volumetric-clouds/>
  - Stormscapes 2020: <https://research.google/pubs/stormscapes-simulating-cloud-dynamics-in-the-now/>
- **人物・動物・建物**
  - Markosian et al. 1999: <https://cs.brown.edu/~jhughes/papers/Markosian-SAC-1999/paper.pdf>
  - Lengyel et al. 2001: <https://www.hhoppe.com/fur.pdf>
  - Interior mapping: <https://80.lv/articles/interior-mapping-rendering-real-rooms-without-geometry>
- **岩肌と高山の見た目**
  - Grimming 13: <https://commons.wikimedia.org/wiki/File:Grimming_13.jpg>
  - Cairn on Piz Forbesch: <https://commons.wikimedia.org/wiki/File:Cairn_on_Piz_Forbesch.jpg>
  - Category:Screes: <https://commons.wikimedia.org/wiki/Category:Screes>
  - Category:Alpine tundras: <https://commons.wikimedia.org/wiki/Category:Alpine_tundras>
- **大気**
  - Hillaire 2020: <https://sebh.github.io/publications/egsr2020.pdf>
- **後処理**
  - AMD FidelityFX FSR: <https://github.com/GPUOpen-Effects/FidelityFX-FSR>
- **WebGPUの対応状況**
  - gpuweb Implementation Status: <https://github.com/gpuweb/gpuweb/wiki/Implementation-Status>

### 調査で見つけたが、実装には使っていないもの

- **ガウシアンスプラッティング**
  - Mesh2Splat: <https://radiancefields.com/mesh2splat-instant-3d-mesh-conversion-to-3d-gaussian-splatting>
  - WebSplatter: <https://websplatter.github.io/>
  - Gaussian-Splat-Lite: <https://github.com/WilliamLiu-1997/Gaussian-Splat-Lite>
  - splatworld: <https://github.com/apoage/splatworld>
- **水流**
  - Procedural Riverscapes 2019: <https://diglib.eg.org/handle/10.1111/cgf13814?show=full>
- **雲**
  - Nubis Cubed 2023: <https://advances.realtimerendering.com/s2023/Nubis%20Cubed%20(Advances%202023).pdf>
