"""Taxonomy khía cạnh (mục 4.2 của đề xuất): 8 khía cạnh gốc + 3 khía cạnh thêm ở bản 2.2.

Đây là nguồn duy nhất cho tên khía cạnh: pipeline, schema, demo và test đều import từ đây.
Khi Bước 2 (mở rộng bằng danh từ phổ biến) xong, thêm từ khóa vào KEYWORDS và tăng LEXICON_VERSION.
"""

LEXICON_VERSION = "v3"

# Khóa chuẩn (dùng trong mọi file dữ liệu) -> nhãn tiếng Việt cho demo
ASPECTS = {
    "battery": "Pin",
    "camera": "Camera",
    "display": "Màn hình",
    "performance": "Hiệu năng",
    "price": "Giá / Giá trị",
    "design": "Thiết kế",
    "durability": "Độ bền",
    "fit": "Tương thích / Vừa vặn",
    # v2.2: thêm từ danh sách ứng viên (cụm danh từ phổ biến) và đo tần suất trên review train
    "install": "Lắp đặt",
    "protection": "Bảo vệ",
    "grip": "Độ bám / Giữ chắc",
}
ASPECT_KEYS = tuple(ASPECTS)

# Từ khóa gốc. Cụm nhiều từ được khớp trước từ đơn. Đã bỏ "case" và "power" đứng một mình.
KEYWORDS = {'battery': ['battery',
             'battery life',
             'charge',
             'charging',
             'lasts',
             'mah',
             'power bank',
             'wireless',
             'end',
             'extra',
             'next',
             'solar',
             'current',
             'center',
             'sun',
             'morning'],
 'camera': ['camera', 'photo', 'picture', 'lens', 'video', 'selfie'],
 'display': ['screen',
             'display',
             'brightness',
             'resolution',
             'touch',
             'fingerprint',
             'fingerprint reader',
             'watch face',
             'privacy',
             'finger print',
             'film',
             'curved'],
 'performance': ['speed', 'fast', 'slow', 'lag', 'performance', 'processor', 'app', 'android', 'bluetooth'],
 'price': ['price', 'priced', 'value', 'money', 'cost', 'cheap', 'worth', 'expensive'],
 'design': ['design',
            'look',
            'color',
            'size',
            'weight',
            'feel',
            'slim',
            'pocket',
            'black',
            'actual',
            'face',
            'blue',
            'silicone',
            'leather',
            'style',
            'white',
            'green',
            'rear',
            'pink',
            'purple',
            'texture',
            'large',
            'smaller',
            'larger',
            'silver',
            'rose'],
 'durability': ['durable',
                'sturdy',
                'quality',
                'broke',
                'cracked',
                'scratch',
                'lasted',
                'material',
                'metal',
                'rubber',
                'durability',
                'red',
                'expectations',
                'outer',
                'case feel',
                'water',
                'build'],
 'fit': ['fit',
         'fits',
         'compatible',
         'port',
         'cable',
         'connect',
         'cover',
         'wall',
         'plug',
         'clip',
         'clasp',
         'standard',
         'table',
         'lightning',
         'clamp',
         'outlet',
         'fold',
         'holes',
         'neck',
         'cutouts',
         'mirror',
         'hole',
         'pins',
         'ball',
         'links',
         'prongs'],
 'install': ['install',
             'installed',
             'installation',
             'installing',
             'apply',
             'applied',
             'bubble',
             'align',
             'alignment',
             'instructions',
             'set up',
             'setup',
             'kit',
             'third'],
 'protection': ['protect',
                'protects',
                'protected',
                'protection',
                'protective',
                'drop',
                'dropped',
                'shockproof',
                'edges',
                'corners',
                'overall',
                'corner',
                'raised',
                'ground',
                'bumper'],
 'grip': ['grip',
          'magnet',
          'magnetic',
          'suction',
          'adhesive',
          'hold',
          'holds',
          'hand',
          'bottom',
          'finger',
          'base',
          'entire',
          'built',
          'surface',
          'belt',
          'cup',
          'mag']}
# Từ khóa tự mang cảm xúc (mục 4.3, Bước 4): tính cảm xúc của chính nó với khoảng cách 1.
SELF_POLAR = {
    "durable": 1, "sturdy": 1, "fast": 1,
    "cheap": -1, "expensive": -1, "slow": -1, "lag": -1, "broke": -1, "cracked": -1,
    "bubble": -1,  # "no bubbles" -> dương sau phủ định
}

# Từ điển bổ sung theo miền [KN]: từ mà Opinion Lexicon chung bỏ sót hoặc gán sai cho miền điện thoại.
DOMAIN_LEXICON = {
    "lasts": 1, "snug": 1, "drains": -1, "died": -1, "cracked": -1, "loose": -1,
    "survive": 1, "survived": 1, "survives": 1,
}

# Từ phụ thuộc ngữ cảnh: từ cảm xúc -> {từ khóa khía cạnh: cực}. Chỉ thêm luật sau khi phân tích lỗi trên tập dev.
CONTEXT_RULES = {
    "long": {"battery": 1, "battery life": 1, "lasts": 1, "charge": -1, "charging": -1},
    "short": {"battery": -1, "battery life": -1, "cable": -1},
    "quick": {"charge": 1, "charging": 1},
    "quickly": {"charge": 1, "charging": 1},
    # v2.3: "high quality", "low price(d)" (chỉ tính khi đứng gần, xem NEAR_CONTEXT_WORDS)
    "high": {"quality": 1, "price": -1, "priced": -1, "cost": -1},
    "low": {"quality": -1, "price": 1, "priced": 1, "cost": 1},
}
# Từ chỉ mang cảm xúc theo ngữ cảnh khi cách từ khóa tối đa NEAR_CONTEXT_DISTANCE từ
# ("high quality at a low price": "high" không áp lên "price").
NEAR_CONTEXT_WORDS = {"high", "low"}
NEAR_CONTEXT_DISTANCE = 3

# ---- Luật bổ sung v2.1 (soi tay 60 ví dụ trên toàn bộ review train, 11/12/2026) ----
# Tên sản phẩm của danh mục, không phải khía cạnh (cùng lý do bỏ "case"). Khớp cả dạng số nhiều.
PRODUCT_PHRASES = ["screen protector", "camera protector", "lens protector", "camera lens protector"]
# v2.3: bộ phận của ốp lưng / miếng dán và ảnh minh họa của sản phẩm, không phải khía cạnh Camera
# ("camera hole", "camera visor", "true to the picture", "see attached photo"). So khớp sau khi bỏ "s" cuối.
IGNORE_PHRASES = ["camera hole", "camera cutout", "camera cut out", "camera opening", "camera visor",
                  "camera bump", "camera area", "attached photo", "attached picture", "to the picture",
                  "in the picture", "in the photo", "like the picture", "as the picture", "from the picture"]

# "cheap" nói về chất lượng (Durability), không phải giá, khi đứng sau look/feel/made... hoặc trước plastic/material.
CHEAP_QUALITY_BEFORE = {"look", "looks", "looked", "looking", "feel", "feels", "felt", "seem", "seems", "seemed",
                        "made", "built", "plastic", "material", "quality"}
CHEAP_QUALITY_AFTER = {"plastic", "material", "quality", "feel", "feeling", "made", "build", "construction"}

# "fit/fits", "protects", "holds" dùng như động từ thì tự mang cảm xúc dương
# ("fits my phone"; "doesn't fit" -> âm sau phủ định).
# Dùng như danh từ (đứng sau từ hạn định hoặc tính từ cảm xúc: "great fit", "the fit") thì không.
VERB_SELF_POLAR = {"fit": 1, "fits": 1, "protect": 1, "protects": 1, "hold": 1, "holds": 1}
DETERMINERS = {"the", "a", "an", "this", "that", "its", "my", "your", "their",
               "correct", "right", "proper", "exact"}

# "like" là giới từ ("looks like") hoặc "like to" thì không phải từ khen.
LIKE_PREV = {"look", "looks", "looked", "looking", "feel", "feels", "felt", "seem", "seems", "seemed", "sound",
             "sounds", "more", "less", "just", "exactly", "something", "anything", "nothing", "would", "things"}
LIKE_NEXT = {"to"}

# "easy/easily/quickly/fast" ngay sau từ hư hỏng là nhấn mạnh tiêu cực ("broke easily", "scratches easily").
DAMAGE_WORDS = {"break", "breaks", "broke", "broken", "scratch", "scratches", "scratched", "crack", "cracks",
                "cracked", "bend", "bends", "bent", "tear", "tears", "tore", "peel", "peels", "peeled", "dent",
                "dents", "shatter", "shatters", "shattered", "fall", "falls", "fell", "slip", "slips", "wear",
                "wears", "drain", "drains", "drained", "die", "dies", "died"}
DAMAGE_INTENSIFIERS = {"easy", "easily", "quick", "quickly", "fast"}

# "fast"/"slow" đứng cạnh các từ này được gán vào Battery, không gán vào Performance.
CHARGE_WORDS = {"charge", "charging", "charger", "charges", "charged"}
SPEED_WORDS = {"fast", "slow", "faster", "slower", "quick", "quickly"}

# Mệnh đề có các từ này nói về giao hàng / người bán -> bỏ qua.
# v2.3: bỏ "package": phần lớn mệnh đề có "package" nói về đồ đi kèm ("the package comes with instructions"),
# không phải giao hàng.
SHIPPING_WORDS = {"shipping", "delivery", "shipped", "arrived", "seller", "delivered", "ship"}

NEGATIONS = {
    "not", "no", "never", "hardly", "barely", "without", "nothing",
    "dont", "doesnt", "didnt", "isnt", "wasnt", "arent", "werent", "cant", "wont", "couldnt", "wouldnt",
}
NEGATION_WINDOW = 4  # số từ tối đa đứng trước từ cảm xúc, trong cùng mệnh đề
OPINION_WINDOW = 5  # cửa sổ ±5 từ quanh từ khía cạnh
CONTRAST_WORDS = ("but", "however", "although", "though")
