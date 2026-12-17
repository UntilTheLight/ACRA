"""Exact reference checksums and public data acquisition metadata."""

# These constants include only public-dataset file hashes, trial labels,
# trial onsets, and preprocessing parameters.

THIELEN_MANIFEST = r"""{
  "status": "complete",
  "subjects": [
    {
      "subject": 1,
      "file": "data/processed/sub-01.npz",
      "sha256": "3ef6aec0c3a0a588fe067eee56776f45eda58bcb6f39397361e7ad000e97d6af",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-01/block_1/sub-01_20181128_block_1_main_eeg.gdf",
          "gdf_sha256": "6824f64d00878b39407c98afeab2f6a933853e2fe7ed99b2ac8db16786e787ce",
          "labels": "sourcedata/offline/sub-01/block_1/trainlabels.mat",
          "label_sha256": "1505dbaacf78696fe49a538acfb20afb16a5fe735421f14126e882695b9179d9",
          "onsets": [
            5946,
            22732,
            39510,
            56280,
            73066,
            89853,
            106622,
            123417,
            140246,
            157041,
            173836,
            190614,
            207435,
            224213,
            240982,
            257769,
            274555,
            291333,
            308154,
            324974
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-01/block_2/sub-01_20181128_block_2_main_eeg.gdf",
          "gdf_sha256": "d061df3b2ec251d2b3d1a3c43841bbe16dc2814eab6a3bab495b0c9b1c10ed76",
          "labels": "sourcedata/offline/sub-01/block_2/trainlabels.mat",
          "label_sha256": "ab67980727b5344827c47847bf539d3758131d824b5680179c9b580ab953efc7",
          "onsets": [
            5644,
            22422,
            39209,
            55986,
            72764,
            89551,
            106337,
            123115,
            139902,
            156705,
            173492,
            190270,
            207048,
            223834,
            240612,
            257433,
            274211,
            290989,
            307810,
            324630
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-01/block_3/sub-01_20181128_block_3_main_eeg.gdf",
          "gdf_sha256": "f05e75100c546086176bbc288cf5ee0e17e1d7ba080d5c970602e6f75035431e",
          "labels": "sourcedata/offline/sub-01/block_3/trainlabels.mat",
          "label_sha256": "cbe6fd9f0070d8a9fdf350b6e79d2245f7271aae84f1f12f524daea32fcf2773",
          "onsets": [
            5652,
            22430,
            39208,
            55994,
            72772,
            89550,
            106337,
            123123,
            139901,
            156679,
            173466,
            190278,
            207056,
            223834,
            240620,
            257398,
            274219,
            291005,
            307817,
            324638
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-01/block_4/sub-01_20181128_block_4_main_eeg.gdf",
          "gdf_sha256": "0970e0fd0525b2f7c0a292a1cf5c29edd882dd22ce71767bc201bad0d2fb5ef4",
          "labels": "sourcedata/offline/sub-01/block_4/trainlabels.mat",
          "label_sha256": "456c79a84bd953d2d3f470c9046bfc6cceeffe8653389ce475150673aeac8a2d",
          "onsets": [
            5549,
            22318,
            39113,
            55891,
            72669,
            89456,
            106234,
            123080,
            139875,
            156653,
            173431,
            190217,
            206995,
            223773,
            240560,
            257338,
            274116,
            290911,
            307723,
            324535
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-01/block_5/sub-01_20181128_block_5_main_eeg.gdf",
          "gdf_sha256": "aae280e87589e3a91a9a0cf4ec5669525ecd30126cd2f449ac7783a560984695",
          "labels": "sourcedata/offline/sub-01/block_5/trainlabels.mat",
          "label_sha256": "3302c8129e5d28131a05ac5cfcbb6e107c3b5558e32c8dbf84d138a74fa91040",
          "onsets": [
            5477,
            22246,
            39041,
            55819,
            72588,
            89383,
            106161,
            122931,
            139726,
            156504,
            173282,
            190068,
            206855,
            223633,
            240419,
            257214,
            274009,
            290787,
            307608,
            324429
          ]
        }
      ]
    },
    {
      "subject": 2,
      "file": "data/processed/sub-02.npz",
      "sha256": "b8bc76a122f98c9558e9bbf8cd5f8b9569d94e5e5e1fb926d17dc3e79fb4c9d0",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-02/block_1/sub-02_20181206_block_1_main_eeg.gdf",
          "gdf_sha256": "c18e7a04b676574a20d9c505af1e1afc1f89c32555188c53aa41c5422f1b873e",
          "labels": "sourcedata/offline/sub-02/block_1/trainlabels.mat",
          "label_sha256": "01819205d74678ec73cc35c65a9c5d44e4e5ec29b9467246d17665b3b9b54ac2",
          "onsets": [
            5746,
            22533,
            39311,
            56089,
            72867,
            89645,
            106440,
            123218,
            140030,
            156808,
            173586,
            190372,
            207150,
            223928,
            240723,
            257535,
            274322,
            291142,
            307954,
            324767
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-02/block_2/sub-02_20181206_block_2_main_eeg.gdf",
          "gdf_sha256": "8ffa9aed4722b6bb8b3fc5a3ca8e244458e53cfbc9447d818a73d3592a1941bc",
          "labels": "sourcedata/offline/sub-02/block_2/trainlabels.mat",
          "label_sha256": "9904cd298812323efbe66bec9608684ef76625225ebcca58e1580143bf83ced3",
          "onsets": [
            5669,
            22446,
            39216,
            56011,
            72789,
            89558,
            106353,
            123131,
            139909,
            156696,
            173474,
            190252,
            207038,
            223816,
            240594,
            257381,
            274159,
            290979,
            307791,
            324603
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-02/block_3/sub-02_20181206_block_3_main_eeg.gdf",
          "gdf_sha256": "f123952f3e59758e8ee384d1313d137669b4bba12a4d83a45801a969873c3992",
          "labels": "sourcedata/offline/sub-02/block_3/trainlabels.mat",
          "label_sha256": "ae9ceeebd9dc3fd7cb0ee42541d443a47ea1f7a5db1ee07cf57e5c247ca83251",
          "onsets": [
            5562,
            22340,
            39127,
            55905,
            72674,
            89546,
            106324,
            123110,
            139888,
            156666,
            173444,
            190231,
            207009,
            223787,
            240573,
            257377,
            274163,
            290992,
            307805,
            324625
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-02/block_4/sub-02_20181206_block_4_main_eeg.gdf",
          "gdf_sha256": "e01af1cce3194f61893a6356460bfda1ffb4e39f3054077f53c489ce6aa50617",
          "labels": "sourcedata/offline/sub-02/block_4/trainlabels.mat",
          "label_sha256": "738a6db5f158dce3bfffa2d2f448ef53b74e9511f2ba68bce270b18412a20515",
          "onsets": [
            5674,
            22452,
            39239,
            56017,
            72795,
            89573,
            106359,
            123146,
            139924,
            156710,
            173488,
            190300,
            207078,
            223856,
            240642,
            257420,
            274198,
            291019,
            307840,
            324660
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-02/block_5/sub-02_20181206_block_5_main_eeg.gdf",
          "gdf_sha256": "1d0f68ebea1efd6402ed4e746d5756418998877264270a1515995a3247e2382a",
          "labels": "sourcedata/offline/sub-02/block_5/trainlabels.mat",
          "label_sha256": "bfb4d25e7272a5c868275debd9bfdd1d118305653d2c453065733a80ffd0b310",
          "onsets": [
            5591,
            22369,
            39138,
            55933,
            72720,
            89498,
            106276,
            123054,
            139831,
            156618,
            173396,
            190174,
            206943,
            223738,
            240516,
            257286,
            274081,
            290901,
            307705,
            324500
          ]
        }
      ]
    },
    {
      "subject": 3,
      "file": "data/processed/sub-03.npz",
      "sha256": "a13b48613ddac57e939a30d4e811da50ca9ab29d0b387c44b1fb5caa6f3af9c7",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-03/block_1/sub-03_20181217_block_1_main_eeg.gdf",
          "gdf_sha256": "f9c88f8ca798643bd7beb66b0db0fbc081ed4a8c2746f1a51a72e53ef3f753af",
          "labels": "sourcedata/offline/sub-03/block_1/trainlabels.mat",
          "label_sha256": "9f3c70e70fe1dda83559074ed8cf7dc3d80e28d3f6067974c552a30ae03c4fe0",
          "onsets": [
            5564,
            22342,
            39111,
            55906,
            72684,
            89462,
            106249,
            123026,
            139804,
            156582,
            173369,
            190147,
            206925,
            223711,
            240489,
            257267,
            274054,
            290857,
            307644,
            324473
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-03/block_2/sub-03_20181217_block_2_main_eeg.gdf",
          "gdf_sha256": "a1412f2c873b0ff9d7a37e48ca1bc62ee8128ea0acf38bae5c0ea15bc7aeabf0",
          "labels": "sourcedata/offline/sub-03/block_2/trainlabels.mat",
          "label_sha256": "00ac55a8d91a6a6fa7c00008f2c0231ff642ff7b1861a821e2e38901a645730a",
          "onsets": [
            5622,
            22400,
            39195,
            55973,
            72751,
            89538,
            106324,
            123102,
            139880,
            156666,
            173444,
            190223,
            207043,
            223855,
            240676,
            257454,
            274240,
            291044,
            307873,
            324694
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-03/block_3/sub-03_20181217_block_3_main_eeg.gdf",
          "gdf_sha256": "690b06c599d1573370356cbf6efe03788a8477fd45ef0a864c990f42e9954492",
          "labels": "sourcedata/offline/sub-03/block_3/trainlabels.mat",
          "label_sha256": "c2343a87753954ec2be8605f1fcf19f2ff5d82005e4b13e6a50d1486a8db4a7c",
          "onsets": [
            5609,
            22395,
            39173,
            55951,
            72738,
            89516,
            106294,
            123072,
            139858,
            156679,
            173482,
            190277,
            207055,
            223833,
            240620,
            257398,
            274218,
            291039,
            307851,
            324663
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-03/block_4/sub-03_20181217_block_4_main_eeg.gdf",
          "gdf_sha256": "bd3fcdc642416ce4bb54a21c4537b1fa296c6e588080548d02ad5f34cfc8e00c",
          "labels": "sourcedata/offline/sub-03/block_4/trainlabels.mat",
          "label_sha256": "3765e9c57632ae7e999ad779915b1940216cb0300923841a7c69c16c9e9a4c29",
          "onsets": [
            5591,
            22369,
            39139,
            55934,
            72712,
            89566,
            106353,
            123131,
            139977,
            156772,
            173559,
            190371,
            207174,
            223969,
            240747,
            257517,
            274303,
            291115,
            307936,
            324722
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-03/block_5/sub-03_20181217_block_5_main_eeg.gdf",
          "gdf_sha256": "5a8a2e3801686f3b5c097670e4fc5e1e7bae934de62d8bc4ca6663adca520f4d",
          "labels": "sourcedata/offline/sub-03/block_5/trainlabels.mat",
          "label_sha256": "97d0b6c2b6e9d3797bd212d545740247ed7b9c1690fe87df281afb4ae807950c",
          "onsets": [
            5525,
            22312,
            39090,
            55859,
            72654,
            89432,
            106219,
            123005,
            139783,
            156561,
            173347,
            190151,
            206937,
            223724,
            240502,
            257288,
            274101,
            290904,
            307733,
            324554
          ]
        }
      ]
    },
    {
      "subject": 4,
      "file": "data/processed/sub-04.npz",
      "sha256": "77624403ea411ce234b38ea5aeba2a5bb5f97821321dec3e78e00a9e45aacab7",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-04/block_1/sub-04_20181217_block_1_main_eeg.gdf",
          "gdf_sha256": "9e02d4fdea5d5462d29e717ce9eb117c9756a5033adb3e07b1fe4aed8f136970",
          "labels": "sourcedata/offline/sub-04/block_1/trainlabels.mat",
          "label_sha256": "f25a09f69ff179d61fc44d2484fbb5bd8dffa9fd50f0711979bb562adcb97a6c",
          "onsets": [
            5572,
            22350,
            39120,
            55915,
            72693,
            89471,
            106240,
            123035,
            139813,
            156599,
            173386,
            190198,
            207078,
            223873,
            240651,
            257429,
            274216,
            291019,
            307840,
            324669
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-04/block_2/sub-04_20181217_block_2_main_eeg.gdf",
          "gdf_sha256": "d03846f1471862d853bf5696753933ce0314c051852f3cfac23cb88012516231",
          "labels": "sourcedata/offline/sub-04/block_2/trainlabels.mat",
          "label_sha256": "dc8e5f91faf164b4cb2c29f6258019e9d23d0eb051928d5f2d5f240b03c61bbf",
          "onsets": [
            5575,
            22345,
            39140,
            55918,
            72687,
            89482,
            106260,
            123047,
            139833,
            156628,
            173423,
            190201,
            206979,
            223766,
            240544,
            257364,
            274193,
            291006,
            307809,
            324638
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-04/block_3/sub-04_20181217_block_3_main_eeg.gdf",
          "gdf_sha256": "aa67fbac784f94e77fa3dfbf434942f038b775ecd17cec6e84eef241556b1296",
          "labels": "sourcedata/offline/sub-04/block_3/trainlabels.mat",
          "label_sha256": "50d095c6aceb5aa7c5d59207e20af870b0f1798d17b571d77a64c57b1d8f6b15",
          "onsets": [
            5532,
            22301,
            39096,
            55874,
            72652,
            89430,
            106225,
            122986,
            139764,
            156559,
            173337,
            190115,
            206901,
            223679,
            240457,
            257244,
            274022,
            290842,
            307663,
            324466
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-04/block_4/sub-04_20181217_block_4_main_eeg.gdf",
          "gdf_sha256": "36e66bafa5c4ab1f7a2949f5bdae54f60122dae6b74be939c5c9c0f11ff919ed",
          "labels": "sourcedata/offline/sub-04/block_4/trainlabels.mat",
          "label_sha256": "d4b50e7e6661bcabc32fd333595a902ba13800e118b35709bb2779720b721c54",
          "onsets": [
            5524,
            22310,
            39088,
            55875,
            72653,
            89431,
            106209,
            122995,
            139773,
            156551,
            173337,
            190124,
            206936,
            223714,
            240492,
            257279,
            274065,
            290877,
            307698,
            324501
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-04/block_5/sub-04_20181217_block_5_main_eeg.gdf",
          "gdf_sha256": "3c76bee26e865a70ca5278de1f0a624c6a06f0b13912cdd16ef8d12d333b1df9",
          "labels": "sourcedata/offline/sub-04/block_5/trainlabels.mat",
          "label_sha256": "4ffbdb99b29c990dc5c03345a4400ac94c14ca6031e3739ed7e953317f09a4c7",
          "onsets": [
            5656,
            22433,
            39288,
            56075,
            72853,
            89631,
            106426,
            123204,
            139982,
            156768,
            173563,
            190358,
            207136,
            223914,
            240700,
            257478,
            274256,
            291069,
            307898,
            324718
          ]
        }
      ]
    },
    {
      "subject": 5,
      "file": "data/processed/sub-05.npz",
      "sha256": "d32c2af923f9a61257e8b30534a9844a97f52558f3478437cb7da5f01a890a65",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-05/block_1/sub-05_20181217_block_1_main_eeg.gdf",
          "gdf_sha256": "63bd5b0e91b1aaf9ffe5a2b09f4b9c8a85c75c7f624681841fc530c08aa5567e",
          "labels": "sourcedata/offline/sub-05/block_1/trainlabels.mat",
          "label_sha256": "034360dbbe1bcfa63438236b5e5e63cdea4a125ac56c3f47bbe2e6992e03577e",
          "onsets": [
            5575,
            22361,
            39139,
            55926,
            72712,
            89490,
            106268,
            123055,
            139832,
            156610,
            173397,
            190209,
            206996,
            223774,
            240594,
            257406,
            274235,
            291048,
            307860,
            324680
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-05/block_2/sub-05_20181217_block_2_main_eeg.gdf",
          "gdf_sha256": "5ebac87f15d64c134fa75bd73c42c4684daa2b6b07874ae78b91e0a50940fe25",
          "labels": "sourcedata/offline/sub-05/block_2/trainlabels.mat",
          "label_sha256": "c1e607332c3f6eb306e995380441862efef949d8d89cd5db0ad752463fd8b80a",
          "onsets": [
            5563,
            22350,
            39136,
            55914,
            72701,
            89496,
            106334,
            123112,
            139890,
            156710,
            173522,
            190300,
            207087,
            223865,
            240651,
            257472,
            274275,
            291062,
            307891,
            324695
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-05/block_3/sub-05_20181217_block_3_main_eeg.gdf",
          "gdf_sha256": "e2d2df9d0b02ccb70df214d109090ba4a933f6253056d058e56ea1d96c550c80",
          "labels": "sourcedata/offline/sub-05/block_3/trainlabels.mat",
          "label_sha256": "d60e895350584a50bb9b56cffe61cad251deb6e3c72ca468bd6746ec28dd20f6",
          "onsets": [
            5565,
            22343,
            39112,
            55899,
            72676,
            89454,
            106249,
            123027,
            139797,
            156592,
            173370,
            190148,
            206943,
            223738,
            240533,
            257311,
            274089,
            290910,
            307730,
            324551
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-05/block_4/sub-05_20181217_block_4_main_eeg.gdf",
          "gdf_sha256": "ae19cfcc8b70f85a1fc38b9ab4b978322bd9b63ff18b72d940be80ec1e70430b",
          "labels": "sourcedata/offline/sub-05/block_4/trainlabels.mat",
          "label_sha256": "7b810e8857d3f18a15ddf40dcc314c64027f8b3b3542f704c3cb283d6a728a82",
          "onsets": [
            5741,
            22528,
            39314,
            56092,
            72870,
            89656,
            106434,
            123212,
            139999,
            156794,
            173589,
            190367,
            207188,
            223974,
            240786,
            257607,
            274385,
            291205,
            308026,
            324847
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-05/block_5/sub-05_20181217_block_5_main_eeg.gdf",
          "gdf_sha256": "1094499d5da450f044db5b733d69b5a8817def903f0d2f429e79603bdf92e7f4",
          "labels": "sourcedata/offline/sub-05/block_5/trainlabels.mat",
          "label_sha256": "cabc9a26e437f2beda06058e167ca8cd4338844e7ea7f02e802ec206c9be5b3e",
          "onsets": [
            5582,
            22377,
            39206,
            56001,
            72796,
            89574,
            106352,
            123139,
            139917,
            156686,
            173481,
            190259,
            207037,
            223815,
            240602,
            257380,
            274166,
            290978,
            307799,
            324619
          ]
        }
      ]
    },
    {
      "subject": 6,
      "file": "data/processed/sub-06.npz",
      "sha256": "19dc5e1ef9dfe1a332d13690e88a43f1d3a180e9b91bd7be05b11dedf98080de",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-06/block_1/sub-06_20181218_block_1_main_eeg.gdf",
          "gdf_sha256": "9f15329d21c29de0b1332df7a332b03a1f03d634f48d34c07c688d21509cacfe",
          "labels": "sourcedata/offline/sub-06/block_1/trainlabels.mat",
          "label_sha256": "bed39ebeaf3dadcb9bf66792db5c531fca6c6d0b3c38ded1d57c092c2bd395ac",
          "onsets": [
            5492,
            22270,
            39048,
            55817,
            72612,
            89399,
            106177,
            122963,
            139741,
            156519,
            173331,
            190118,
            206896,
            223682,
            240494,
            257272,
            274059,
            290863,
            307692,
            324512
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-06/block_2/sub-06_20181218_block_2_main_eeg.gdf",
          "gdf_sha256": "0b7c93c627e8a24957059aa278838a4d7a197e3d9fbddf63a420e5c5da091164",
          "labels": "sourcedata/offline/sub-06/block_2/trainlabels.mat",
          "label_sha256": "30617b888207daea0de596e0a5a6bc405e624c73062c949be302d58f10b7f4bf",
          "onsets": [
            5595,
            22390,
            39151,
            55938,
            72707,
            89502,
            106280,
            123050,
            139845,
            156622,
            173400,
            190187,
            206965,
            223785,
            240563,
            257384,
            274162,
            290983,
            307803,
            324624
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-06/block_3/sub-06_20181218_block_3_main_eeg.gdf",
          "gdf_sha256": "ac914dcfd9e6a431b785412f90c72ac03142238f9074dc2c7f937424f827c94f",
          "labels": "sourcedata/offline/sub-06/block_3/trainlabels.mat",
          "label_sha256": "7ec8f7fa67cf0c539f843c8b6b08ed03d6c77300067650da73ea862a1d142c17",
          "onsets": [
            5552,
            22330,
            39117,
            55895,
            72681,
            89459,
            106246,
            123023,
            139801,
            156588,
            173400,
            190178,
            206956,
            223742,
            240520,
            257298,
            274076,
            290889,
            307718,
            324538
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-06/block_4/sub-06_20181218_block_4_main_eeg.gdf",
          "gdf_sha256": "27c5a2b646c96871224d078faf5e5498779ea947c2d460b1b4878b06755978a7",
          "labels": "sourcedata/offline/sub-06/block_4/trainlabels.mat",
          "label_sha256": "6bfdc2c727038405789a8f35a5f3fcbc3b150e3750a511a022404e4f3d9911e0",
          "onsets": [
            5611,
            22389,
            39167,
            55936,
            72731,
            89509,
            106279,
            123074,
            139852,
            156630,
            173416,
            190194,
            206972,
            223758,
            240545,
            257323,
            274109,
            290921,
            307734,
            324554
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-06/block_5/sub-06_20181218_block_5_main_eeg.gdf",
          "gdf_sha256": "1518dbb5627230e761449206c2dc67ecafc5b989573bdc685dbdc0c567a723d0",
          "labels": "sourcedata/offline/sub-06/block_5/trainlabels.mat",
          "label_sha256": "262ecf6b1a6f13beaf410a782342aa77bc1f6078a2e2d9deb9db4dd70c73f832",
          "onsets": [
            5711,
            22566,
            39335,
            56130,
            72908,
            89677,
            106472,
            123250,
            140028,
            156815,
            173593,
            190422,
            207192,
            223969,
            240756,
            257577,
            274355,
            291175,
            307979,
            324765
          ]
        }
      ]
    },
    {
      "subject": 7,
      "file": "data/processed/sub-07.npz",
      "sha256": "42632fb82454dfc988b82159a57cc15c7319965a6baf954840e4ff29ccf99922",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-07/block_1/sub-07_20181218_block_1_main_eeg.gdf",
          "gdf_sha256": "2539147c3fce14607e159d07019bdd80d20b6a2ea89881274aa25334291d7b8f",
          "labels": "sourcedata/offline/sub-07/block_1/trainlabels.mat",
          "label_sha256": "fda6a775e706f0e851a086dc88b87b088277f5cf6fac36722cb1cc6b1287e3f8",
          "onsets": [
            5609,
            22404,
            39182,
            55960,
            72746,
            89524,
            106345,
            123123,
            139901,
            156687,
            173465,
            190243,
            207030,
            223808,
            240586,
            257372,
            274150,
            290971,
            307800,
            324612
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-07/block_2/sub-07_20181218_block_2_main_eeg.gdf",
          "gdf_sha256": "7d29ec171eeddb1bef3f94995d5c0e31d5cfce8b814f69fe05258deb26c9d108",
          "labels": "sourcedata/offline/sub-07/block_2/trainlabels.mat",
          "label_sha256": "938ab849801d44c0bc24b8d73e90ac1f353ccc7c06343e3aba27dfc8a025ece2",
          "onsets": [
            5724,
            22502,
            39289,
            56067,
            72845,
            89631,
            106409,
            123196,
            139982,
            156777,
            173572,
            190350,
            207128,
            223923,
            240735,
            257547,
            274334,
            291137,
            307967,
            324787
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-07/block_3/sub-07_20181218_block_3_main_eeg.gdf",
          "gdf_sha256": "0d4fb92f0924cfbc52599a388637072445b415d2cf97f6f839755bb59c2a841b",
          "labels": "sourcedata/offline/sub-07/block_3/trainlabels.mat",
          "label_sha256": "fed61bb2b2370001af8446096c35f5d1345c6445cfff57b1506e92088ab020d4",
          "onsets": [
            5737,
            22515,
            39285,
            56080,
            72858,
            89627,
            106473,
            123277,
            140055,
            156841,
            173619,
            190397,
            207184,
            223987,
            240782,
            257560,
            274338,
            291159,
            307980,
            324800
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-07/block_4/sub-07_20181218_block_4_main_eeg.gdf",
          "gdf_sha256": "72309e1dd6569acbd61c7a47b316b67d69a761d38deadc5e73d7371d59c4910a",
          "labels": "sourcedata/offline/sub-07/block_4/trainlabels.mat",
          "label_sha256": "41f51993932ede8bb6f830baa52574f2182fc55859671dd670cfcc67d568eadc",
          "onsets": [
            5639,
            22417,
            39204,
            55982,
            72760,
            89546,
            106324,
            123111,
            139897,
            156692,
            173479,
            190257,
            207035,
            223821,
            240599,
            257377,
            274164,
            290976,
            307796,
            324625
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-07/block_5/sub-07_20181218_block_5_main_eeg.gdf",
          "gdf_sha256": "a448d0ef8e77b159105948f01a674d96c33fdbec31083dcbaa405ee76a8e3562",
          "labels": "sourcedata/offline/sub-07/block_5/trainlabels.mat",
          "label_sha256": "24197fd45ede478f60a5a97f2997201370ca1a511c7552a539454201aa5f0d12",
          "onsets": [
            5549,
            22344,
            39122,
            55968,
            72763,
            89549,
            106327,
            123139,
            139926,
            156704,
            173524,
            190345,
            207123,
            223901,
            240679,
            257466,
            274244,
            291064,
            307885,
            324688
          ]
        }
      ]
    },
    {
      "subject": 8,
      "file": "data/processed/sub-08.npz",
      "sha256": "7da95e772854e803fcd9688510d369e578617ae586fc59ecded33b79499b0d5f",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-08/block_1/sub-08_20181219_block_1_main_eeg.gdf",
          "gdf_sha256": "707e25b01668c5858192f175bf6372cec7279986fdba32218047254b2d053643",
          "labels": "sourcedata/offline/sub-08/block_1/trainlabels.mat",
          "label_sha256": "6ef506e121a9ff98e0e7d62feb83d08e823d956a8e1988c3668fbc77bd429c1b",
          "onsets": [
            7366,
            24144,
            40931,
            57717,
            74495,
            91281,
            108059,
            124837,
            141624,
            158419,
            175214,
            191992,
            208770,
            225556,
            242377,
            259164,
            275941,
            292762,
            309574,
            326403
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-08/block_2/sub-08_20181219_block_2_main_eeg.gdf",
          "gdf_sha256": "c256feffd358f170037b0eb6f23a09bd98cc5121d4f7de020c0b7371f7a8edc2",
          "labels": "sourcedata/offline/sub-08/block_2/trainlabels.mat",
          "label_sha256": "af8c5a7e9d396454c24b741507a0aa19bb38f4bff24e181ee9d7b7c0a9411ef9",
          "onsets": [
            6044,
            22839,
            39617,
            56438,
            73267,
            90037,
            106815,
            123601,
            140379,
            157157,
            173935,
            190721,
            207499,
            224286,
            241072,
            257884,
            274662,
            291483,
            308295,
            325107
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-08/block_3/sub-08_20181219_block_3_main_eeg.gdf",
          "gdf_sha256": "b3f243d95aeaabd72e672aa3cdfc25d26f7cdfbe1eae62df80a9a10cc632db6a",
          "labels": "sourcedata/offline/sub-08/block_3/trainlabels.mat",
          "label_sha256": "2380ca49245efdc1a97e7376970e6f29ca0c9798f2b4d7a2f0e6cfc2b493ce8f",
          "onsets": [
            5694,
            22481,
            39267,
            56062,
            72857,
            89635,
            106413,
            123200,
            139978,
            156756,
            173542,
            190320,
            207141,
            223919,
            240696,
            257483,
            274261,
            291082,
            307902,
            324706
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-08/block_4/sub-08_20181219_block_4_main_eeg.gdf",
          "gdf_sha256": "bbd62972198dbf48d244715ceb683d76333da0827279f99cf1d86600b21523c6",
          "labels": "sourcedata/offline/sub-08/block_4/trainlabels.mat",
          "label_sha256": "943f93b2f9e27ffbdfeed2d7a6802dfcadfc92cdd4c6fb80a60e374ed45b487f",
          "onsets": [
            5493,
            22280,
            39058,
            55844,
            72631,
            89409,
            106187,
            122973,
            139751,
            156529,
            173307,
            190094,
            206871,
            223649,
            240436,
            257248,
            274026,
            290847,
            307667,
            324471
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-08/block_5/sub-08_20181219_block_5_main_eeg.gdf",
          "gdf_sha256": "9b9119bcbe13673661b6e5c55f82a431884dd6d7b0a33f7afe91e1baafe6e5e1",
          "labels": "sourcedata/offline/sub-08/block_5/trainlabels.mat",
          "label_sha256": "65de9b67f1acef896d388529184ef0d5fc8e6862a8e82f85b0a71be13d55421c",
          "onsets": [
            5567,
            22345,
            39114,
            55909,
            72687,
            89456,
            106251,
            123029,
            139816,
            156602,
            173380,
            190158,
            206945,
            223757,
            240535,
            257313,
            274091,
            290903,
            307689,
            324501
          ]
        }
      ]
    },
    {
      "subject": 9,
      "file": "data/processed/sub-09.npz",
      "sha256": "0d84d09058e9070fc5427d0db29f2755ea6223737df399329caca1984f04faa0",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-09/block_1/sub-09_20181219_block_1_main_eeg.gdf",
          "gdf_sha256": "027cc4412f0fb50a5460739b049fbbe08cead631d39fa70410a8628b326137c1",
          "labels": "sourcedata/offline/sub-09/block_1/trainlabels.mat",
          "label_sha256": "adc66af2e5c99f15b215e7b3b28d926fdf60eac12925593c4e67f96f8381b57b",
          "onsets": [
            5622,
            22409,
            39187,
            55965,
            72751,
            89529,
            106299,
            123094,
            139872,
            156650,
            173436,
            190214,
            206992,
            223779,
            240582,
            257369,
            274147,
            290976,
            307796,
            324608
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-09/block_2/sub-09_20181219_block_2_main_eeg.gdf",
          "gdf_sha256": "fce3b9646b952d7ee15db353e6400aea8a4b2b3f103843bf329d4b3fd5f99aaa",
          "labels": "sourcedata/offline/sub-09/block_2/trainlabels.mat",
          "label_sha256": "5a4bc250c29229e120d2efc98653e91dc22bbaa55b45fc7fe9129b55aa1dee2b",
          "onsets": [
            5694,
            22480,
            39258,
            56028,
            72823,
            89609,
            106447,
            123242,
            140020,
            156798,
            173585,
            190362,
            207183,
            224004,
            240782,
            257560,
            274346,
            291150,
            307979,
            324799
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-09/block_3/sub-09_20181219_block_3_main_eeg.gdf",
          "gdf_sha256": "72313c24422c57f9ce0287dfeb8c5f0495c5be1e3f3211e86d4a2de8b87c4b7f",
          "labels": "sourcedata/offline/sub-09/block_3/trainlabels.mat",
          "label_sha256": "96d6807b1a2567e8e967c65aa9ed39c966eff026f2a3aaac85646eac9cd7bace",
          "onsets": [
            5610,
            22388,
            39166,
            55952,
            72730,
            89517,
            106303,
            123081,
            139859,
            156680,
            173458,
            190244,
            207056,
            223834,
            240612,
            257399,
            274177,
            290997,
            307801,
            324622
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-09/block_4/sub-09_20181219_block_4_main_eeg.gdf",
          "gdf_sha256": "c1cc91af93ddf6c230057117f7bc42e557a07a74670c69e77c530c1c1738b732",
          "labels": "sourcedata/offline/sub-09/block_4/trainlabels.mat",
          "label_sha256": "27c6bdc1a12bde0b841c4a939a7274b44e57b57b85d28ced8045b162b86ce8fc",
          "onsets": [
            5560,
            22330,
            39125,
            55902,
            72680,
            89476,
            106254,
            123031,
            139818,
            156596,
            173374,
            190152,
            206930,
            223716,
            240503,
            257281,
            274093,
            290913,
            307717,
            324504
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-09/block_5/sub-09_20181219_block_5_main_eeg.gdf",
          "gdf_sha256": "9bc7ba921be58760cae6d8e9ade78c16503acb5e59eedfb69c13e367cc93734e",
          "labels": "sourcedata/offline/sub-09/block_5/trainlabels.mat",
          "label_sha256": "49d332e92d96cd1675e4dd4689aab6591834f0f052d12fd2a55371d87594e58a",
          "onsets": [
            5568,
            22363,
            39141,
            55910,
            72705,
            89483,
            106261,
            123048,
            139826,
            156604,
            173390,
            190168,
            206946,
            223733,
            240511,
            257289,
            274075,
            290887,
            307699,
            324528
          ]
        }
      ]
    },
    {
      "subject": 10,
      "file": "data/processed/sub-10.npz",
      "sha256": "6d1c2662f725e12e06f75219dd35980794312c600ed8bda72424eb015cbe63f7",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-10/block_1/sub-10_20181220_block_1_main_eeg.gdf",
          "gdf_sha256": "89e430dc785c1f25ec5d80d538a4f9a768bde26f914bc775bb45b308e18db5ff",
          "labels": "sourcedata/offline/sub-10/block_1/trainlabels.mat",
          "label_sha256": "98ce2b3fab090b122329bca20c88e442554cf45ac67bb6cce59051de10c9afea",
          "onsets": [
            5513,
            22299,
            39077,
            55864,
            72642,
            89420,
            106198,
            122984,
            139805,
            156583,
            173361,
            190147,
            206942,
            223737,
            240515,
            257293,
            274080,
            290883,
            307670,
            324499
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-10/block_2/sub-10_20181220_block_2_main_eeg.gdf",
          "gdf_sha256": "916638cde81550088f81888de6f3486d7c996ce937f1dec7607318762ec129ee",
          "labels": "sourcedata/offline/sub-10/block_2/trainlabels.mat",
          "label_sha256": "f34b4b74cb012c9236ed94f73b4bc31dbfd31f13886f55c2730b79d6cdf387c9",
          "onsets": [
            5569,
            22356,
            39134,
            55912,
            72698,
            89476,
            106254,
            123041,
            139827,
            156639,
            173417,
            190195,
            206982,
            223760,
            240538,
            257324,
            274128,
            290957,
            307777,
            324598
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-10/block_3/sub-10_20181220_block_3_main_eeg.gdf",
          "gdf_sha256": "37f5479645625230235cd763888ccddef96b029e78b76cb402bb2f18a2ec095e",
          "labels": "sourcedata/offline/sub-10/block_3/trainlabels.mat",
          "label_sha256": "3a805b83131757e3c692762e7dc1f39f04cbfd5b232f27348750d55c8bd91b8e",
          "onsets": [
            5509,
            22287,
            39056,
            55851,
            72629,
            89407,
            106194,
            122971,
            139792,
            156570,
            173357,
            190143,
            206921,
            223733,
            240511,
            257289,
            274076,
            290896,
            307708,
            324529
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-10/block_4/sub-10_20181220_block_4_main_eeg.gdf",
          "gdf_sha256": "839f16860ef25ced0ff4637d3d82cb474d5bd62e657e0a0e91a0d679ffc7a75c",
          "labels": "sourcedata/offline/sub-10/block_4/trainlabels.mat",
          "label_sha256": "17ae3109b6480b4bccd5bc1da64f0a088d8c0883a2ad445c0ebf3db1faac0161",
          "onsets": [
            5655,
            22424,
            39219,
            55997,
            72775,
            89561,
            106339,
            123117,
            139904,
            156707,
            173502,
            190280,
            207101,
            223879,
            240665,
            257469,
            274255,
            291076,
            307888,
            324717
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-10/block_5/sub-10_20181220_block_5_main_eeg.gdf",
          "gdf_sha256": "fc0773405b81b777468cb7577d2af3ace0da67490c91b9925c7b50a0da2565a9",
          "labels": "sourcedata/offline/sub-10/block_5/trainlabels.mat",
          "label_sha256": "a805320b5b356792664c6cf166b24ad8c59fbb400865c8c2bb0374a063017818",
          "onsets": [
            5528,
            22297,
            39092,
            55870,
            72640,
            89435,
            106213,
            122991,
            139777,
            156555,
            173333,
            190119,
            206931,
            223718,
            240530,
            257317,
            274095,
            290915,
            307736,
            324557
          ]
        }
      ]
    },
    {
      "subject": 11,
      "file": "data/processed/sub-11.npz",
      "sha256": "ce0c37f5342ce9515da163242490973e3e8d28aa7910875e23712fc7b54436a5",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-11/block_1/sub-11_20181220_block_1_main_eeg.gdf",
          "gdf_sha256": "0d01b4c81e14258d6f1a6016c1df0a184753f1300fd42b366c92d707928625f8",
          "labels": "sourcedata/offline/sub-11/block_1/trainlabels.mat",
          "label_sha256": "8a42c84dbbfed78ca22cab9f9a60b40a8557b9090b86fd189d83b4e2e27c8da3",
          "onsets": [
            5661,
            22448,
            39226,
            56004,
            72790,
            89568,
            106346,
            123124,
            139919,
            156731,
            173509,
            190330,
            207108,
            223894,
            240707,
            257493,
            274297,
            291126,
            307946,
            324767
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-11/block_2/sub-11_20181220_block_2_main_eeg.gdf",
          "gdf_sha256": "eb821c69d30e98a94a9695d086dc1689b65f167ada961b82f637b9a243fc80bd",
          "labels": "sourcedata/offline/sub-11/block_2/trainlabels.mat",
          "label_sha256": "a1559a6cd610320627c7633ade8183541464eba04cf989da9f99da2a753d2c06",
          "onsets": [
            5610,
            22405,
            39183,
            55961,
            72747,
            89551,
            106346,
            123124,
            139902,
            156688,
            173466,
            190244,
            207030,
            223809,
            240587,
            257373,
            274151,
            290972,
            307792,
            324613
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-11/block_3/sub-11_20181220_block_3_main_eeg.gdf",
          "gdf_sha256": "96f658008998807bbfb8708a0908dd8a3f7ed454b3ba4d9ff5cce646719518d5",
          "labels": "sourcedata/offline/sub-11/block_3/trainlabels.mat",
          "label_sha256": "8191f54d1c98d725f53e25c3548b6c861b54dfe6b192e75ceab6fd5716603b34",
          "onsets": [
            5611,
            22389,
            39167,
            55953,
            72808,
            89586,
            106364,
            123159,
            139937,
            156715,
            173527,
            190322,
            207134,
            223921,
            240733,
            257554,
            274366,
            291186,
            308007,
            324828
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-11/block_4/sub-11_20181220_block_4_main_eeg.gdf",
          "gdf_sha256": "0d0eb66e6ca4e969436ba46ef6085eaade1ae85a69b3172cd94268d3f79d5422",
          "labels": "sourcedata/offline/sub-11/block_4/trainlabels.mat",
          "label_sha256": "e199e2a3da445972b23bcb321ad0df9406698f6a49c3ca8c0503cef3d84ba6dd",
          "onsets": [
            5614,
            22409,
            39187,
            55957,
            72752,
            89530,
            106308,
            123094,
            139872,
            156650,
            173436,
            190214,
            206992,
            223770,
            240557,
            257335,
            274113,
            290933,
            307797,
            324600
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-11/block_5/sub-11_20181220_block_5_main_eeg.gdf",
          "gdf_sha256": "5bb273c805b3b5112ff46267b9ebb18da119f38ccb43b9e3ce1deaded9dcfcb1",
          "labels": "sourcedata/offline/sub-11/block_5/trainlabels.mat",
          "label_sha256": "34b4e024a8f18e618d1b327357bc1fa565e265cbdbae19c4a5c86df8313739f5",
          "onsets": [
            5532,
            22318,
            39105,
            55883,
            72661,
            89430,
            106225,
            123003,
            139781,
            156568,
            173345,
            190123,
            206910,
            223688,
            240466,
            257252,
            274056,
            290877,
            307706,
            324526
          ]
        }
      ]
    },
    {
      "subject": 12,
      "file": "data/processed/sub-12.npz",
      "sha256": "7b23bd32a9f9d46cfaf180e4bae495ad5d10d9f480d6e5840da2a0cf58e22294",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-12/block_1/sub-12_20181220_block_1_main_eeg.gdf",
          "gdf_sha256": "d106f87f4f2ba9237e851446c821f76f31f7d6a4ed344f533f50665886cc1f8e",
          "labels": "sourcedata/offline/sub-12/block_1/trainlabels.mat",
          "label_sha256": "d8a8baad420400c4b1e69cafb0ccc0587a4def7e21243c6dcd3530d7090bb4fd",
          "onsets": [
            5628,
            22406,
            39184,
            55962,
            72740,
            89518,
            106296,
            123091,
            139869,
            156647,
            173434,
            190220,
            207032,
            223853,
            240631,
            257451,
            274229,
            291050,
            307871,
            324691
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-12/block_2/sub-12_20181220_block_2_main_eeg.gdf",
          "gdf_sha256": "fac179dba09083754d8a2e314e139151af8a9e561ae2d2aa2be3b3fab33b6ecf",
          "labels": "sourcedata/offline/sub-12/block_2/trainlabels.mat",
          "label_sha256": "dfa17f1a9841305fa6dd9b853bd5ddd919e2c0f082ea8bf134e01fbcebb07ba5",
          "onsets": [
            5552,
            22330,
            39116,
            55894,
            72664,
            89459,
            106271,
            123057,
            139836,
            156613,
            173400,
            190221,
            206998,
            223819,
            240597,
            257375,
            274162,
            290965,
            307752,
            324530
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-12/block_3/sub-12_20181220_block_3_main_eeg.gdf",
          "gdf_sha256": "0fdc244a5d6e7c94e0cd57e8c82c81282444f4c5c8eaa3dca8c07372ff1070e9",
          "labels": "sourcedata/offline/sub-12/block_3/trainlabels.mat",
          "label_sha256": "0818ca4a58c3e055d9c24a7fe257f8ceecc79a746f661a6c0f5ce3331ee0b35c",
          "onsets": [
            5547,
            22325,
            39095,
            55890,
            72668,
            89488,
            106266,
            123053,
            139831,
            156609,
            173395,
            190173,
            206951,
            223729,
            240516,
            257336,
            274140,
            290969,
            307790,
            324610
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-12/block_4/sub-12_20181220_block_4_main_eeg.gdf",
          "gdf_sha256": "94880394f827519fa9ab5d59e2facda6e5efab25435733f294eb4c5e9aeaab8e",
          "labels": "sourcedata/offline/sub-12/block_4/trainlabels.mat",
          "label_sha256": "8524d656f006f3f1ff805938e05cb1b6ceea08176abeebb4d3739c77197d9a0d",
          "onsets": [
            5626,
            22404,
            39191,
            55977,
            72755,
            89533,
            106320,
            123098,
            139876,
            156662,
            173474,
            190252,
            207030,
            223808,
            240595,
            257373,
            274159,
            290963,
            307792,
            324613
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-12/block_5/sub-12_20181220_block_5_main_eeg.gdf",
          "gdf_sha256": "ec227e9931f7e2ba35e6add5fab2c27c7a9a2bc4c5b49a848527610efab48eb6",
          "labels": "sourcedata/offline/sub-12/block_5/trainlabels.mat",
          "label_sha256": "29ae594ff18a90e3c329a84150b88278c4a082c33de65ed52594c0583c933892",
          "onsets": [
            5613,
            22399,
            39177,
            55955,
            72724,
            89519,
            106297,
            123075,
            139862,
            156640,
            173426,
            190204,
            206982,
            223760,
            240547,
            257325,
            274145,
            290966,
            307770,
            324599
          ]
        }
      ]
    },
    {
      "subject": 13,
      "file": "data/processed/sub-13.npz",
      "sha256": "277df47b0fefc5eb0b7e8c10082649620950c8a10e1c9bf4323f4db49fabf4c2",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-13/block_1/sub-13_20190107_block_1_main_eeg.gdf",
          "gdf_sha256": "a28bb4a9e2db37616187df6076d3dc218872d61a0bb3e38258507db116a48f22",
          "labels": "sourcedata/offline/sub-13/block_1/trainlabels.mat",
          "label_sha256": "d57dab141fa91ecae06d39f6dfe8ed313782d0edfa2bca63e5a18915e7421f3a",
          "onsets": [
            5502,
            22280,
            39058,
            55845,
            72623,
            89392,
            106187,
            122965,
            139743,
            156530,
            173410,
            190197,
            206983,
            223761,
            240547,
            257325,
            274146,
            290967,
            307770,
            324599
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-13/block_2/sub-13_20190107_block_2_main_eeg.gdf",
          "gdf_sha256": "85aa55e54e0c73280cfdc6deb4e672adf9c7f65927a3d833e3c42efec7303f43",
          "labels": "sourcedata/offline/sub-13/block_2/trainlabels.mat",
          "label_sha256": "99f1b3f65e948f184eccfb53d1aac9e3125a1b48a7a565f1957d1bbf8e655c31",
          "onsets": [
            5638,
            22415,
            39202,
            55980,
            72758,
            89544,
            106322,
            123100,
            139878,
            156656,
            173443,
            190221,
            207007,
            223794,
            240606,
            257384,
            274170,
            290982,
            307803,
            324624
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-13/block_3/sub-13_20190107_block_3_main_eeg.gdf",
          "gdf_sha256": "247b467a81593dc6ac24b57eb4af931503bfb893efa6574a84ceb3d0fa275c5c",
          "labels": "sourcedata/offline/sub-13/block_3/trainlabels.mat",
          "label_sha256": "f0590fa252063a5b56f1030cbb96fd43d334fad792111cbefb2c39c28bb7786c",
          "onsets": [
            5513,
            22291,
            39069,
            55855,
            72633,
            89402,
            106197,
            122975,
            139753,
            156540,
            173318,
            190096,
            206882,
            223660,
            240438,
            257225,
            274003,
            290823,
            307636,
            324456
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-13/block_4/sub-13_20190107_block_4_main_eeg.gdf",
          "gdf_sha256": "e402e4fc62d10a2da75f36d7d7a8e076b66133a0968ccd1a32a4ee477c7dacd8",
          "labels": "sourcedata/offline/sub-13/block_4/trainlabels.mat",
          "label_sha256": "607ff9e03357f3aba3f11420f2a176792309135b9206f3deb588205fa6d2142a",
          "onsets": [
            5499,
            22277,
            39046,
            55841,
            72619,
            89397,
            106184,
            122962,
            139731,
            156526,
            173304,
            190082,
            206868,
            223672,
            240467,
            257245,
            274066,
            290886,
            307698,
            324510
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-13/block_5/sub-13_20190107_block_5_main_eeg.gdf",
          "gdf_sha256": "9c15f83af8c135f139e5fb27ebdf8efbc517f4972f2841bfbf393b7ec20e28c7",
          "labels": "sourcedata/offline/sub-13/block_5/trainlabels.mat",
          "label_sha256": "34b37578e499a9a2a8816848ed29f2714e81c5c66c7491cb1084de944e69a5e2",
          "onsets": [
            5425,
            22203,
            38972,
            55767,
            72545,
            89314,
            106101,
            122887,
            139665,
            156452,
            173230,
            190008,
            206786,
            223564,
            240350,
            257128,
            273915,
            290735,
            307539,
            324368
          ]
        }
      ]
    },
    {
      "subject": 14,
      "file": "data/processed/sub-14.npz",
      "sha256": "9e6b43685199256a0c19e1306879cce5c9c0d20b4c31414c9117471cf70eedf1",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-14/block_1/sub-14_20190107_block_1_main_eeg.gdf",
          "gdf_sha256": "dffebb171c2d1ec5e60abe1b70ced5acbed932d22dad0d5ec9e9c263b24ca986",
          "labels": "sourcedata/offline/sub-14/block_1/trainlabels.mat",
          "label_sha256": "7aa2cfcea70569a07f5f6228bdc8c255ff93193ea057047695240dd2e1ad3ae3",
          "onsets": [
            5536,
            22322,
            39100,
            55878,
            72664,
            89443,
            106221,
            122990,
            139785,
            156606,
            173384,
            190162,
            206948,
            223760,
            240547,
            257325,
            274103,
            290923,
            307744,
            324599
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-14/block_2/sub-14_20190107_block_2_main_eeg.gdf",
          "gdf_sha256": "bd1e1b62b50569c4e267c44b464eacb8533835f9dc2d4891061d34ef0681f325",
          "labels": "sourcedata/offline/sub-14/block_2/trainlabels.mat",
          "label_sha256": "2a7ca2d59047555cd3fbaf3785ed8cb4b36e6a9fa1321b726b95038e5325af00",
          "onsets": [
            5614,
            22401,
            39179,
            55957,
            72743,
            89521,
            106299,
            123077,
            139863,
            156641,
            173428,
            190240,
            207026,
            223804,
            240582,
            257369,
            274181,
            291002,
            307831,
            324651
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-14/block_3/sub-14_20190107_block_3_main_eeg.gdf",
          "gdf_sha256": "88436834a703078b1434acb538f7d6485dd8995ddd66db1e73a76b17853bcf99",
          "labels": "sourcedata/offline/sub-14/block_3/trainlabels.mat",
          "label_sha256": "afc7a686f2f7d66eb5d870f074a1050e85f9a57c8d2138e8793dc9034d84a88a",
          "onsets": [
            5491,
            22277,
            39089,
            55876,
            72654,
            89474,
            106252,
            123039,
            139817,
            156595,
            173373,
            190159,
            206937,
            223715,
            240502,
            257280,
            274058,
            290878,
            307699,
            324519
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-14/block_4/sub-14_20190107_block_4_main_eeg.gdf",
          "gdf_sha256": "0ce6f1bcb6b4e617d6b12d867c9b9d2e136e3bd0112f1e1f9b8e903c30568c92",
          "labels": "sourcedata/offline/sub-14/block_4/trainlabels.mat",
          "label_sha256": "9de63f834ede3d3b4d9c8f7e9fb6c1e72e5507b965bc4b141e25b61327353113",
          "onsets": [
            5611,
            22388,
            39175,
            55953,
            72731,
            89517,
            106295,
            123073,
            139851,
            156638,
            173416,
            190194,
            206980,
            223758,
            240536,
            257323,
            274101,
            290921,
            307742,
            324545
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-14/block_5/sub-14_20190107_block_5_main_eeg.gdf",
          "gdf_sha256": "6824bc3b00fd301234c99874880b0a3beeaca374ecfacdba536e7bd8a19db9c1",
          "labels": "sourcedata/offline/sub-14/block_5/trainlabels.mat",
          "label_sha256": "3977cb7cba8331ca718c6930d53d225f49a0d8df3c5728a1a2a59f8ad3ac8bcb",
          "onsets": [
            5609,
            22387,
            39165,
            55934,
            72806,
            89584,
            106353,
            123148,
            139926,
            156713,
            173499,
            190277,
            207089,
            223867,
            240645,
            257432,
            274210,
            291030,
            307851,
            324663
          ]
        }
      ]
    },
    {
      "subject": 15,
      "file": "data/processed/sub-15.npz",
      "sha256": "c0e640525c1012a88666e6f5b85472220bef5abd86c57deae5c15c5fe5f46259",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-15/block_1/sub-15_20190110_block_1_main_eeg.gdf",
          "gdf_sha256": "58cd561abd3c5756dd5d7338475c9a35582eedffa09a46982c9ecbdd9b5944f0",
          "labels": "sourcedata/offline/sub-15/block_1/trainlabels.mat",
          "label_sha256": "ef1a96e88c56a70248b4607adc202d6bf150a647e14a99531f9fc77bc65d90ae",
          "onsets": [
            5545,
            22340,
            39127,
            55904,
            72691,
            89469,
            106247,
            123033,
            139811,
            156589,
            173376,
            190188,
            206974,
            223795,
            240607,
            257394,
            274206,
            291009,
            307839,
            324659
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-15/block_2/sub-15_20190110_block_2_main_eeg.gdf",
          "gdf_sha256": "60a68f1e603544e0fc3fecde01d7862f8c742038c5ad3d2b454bba7a40911abf",
          "labels": "sourcedata/offline/sub-15/block_2/trainlabels.mat",
          "label_sha256": "c16bfdcbb889f1ebc6e57fefdcd47a6ffe9953a5d42402001322dace09124e0f",
          "onsets": [
            5566,
            22335,
            39130,
            55908,
            72686,
            89473,
            106251,
            123029,
            139815,
            156593,
            173371,
            190158,
            206936,
            223714,
            240500,
            257287,
            274099,
            290911,
            307731,
            324595
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-15/block_3/sub-15_20190110_block_3_main_eeg.gdf",
          "gdf_sha256": "dbb2006dcd14df8a9b82909bc787209d482540604d383feb18c8b8f3e95c8888",
          "labels": "sourcedata/offline/sub-15/block_3/trainlabels.mat",
          "label_sha256": "fb6762f110c14b3aaba80641830d4f7feeee3a058416e1488aad43c31b5cd3cf",
          "onsets": [
            5607,
            22402,
            39180,
            55957,
            72744,
            89522,
            106291,
            123086,
            139864,
            156642,
            173429,
            190207,
            206985,
            223771,
            240575,
            257370,
            274148,
            290968,
            307789,
            324593
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-15/block_4/sub-15_20190110_block_4_main_eeg.gdf",
          "gdf_sha256": "753ff433e20029c052ec223d402771e56aa89e0cd6124938e6754f85b92ed7ac",
          "labels": "sourcedata/offline/sub-15/block_4/trainlabels.mat",
          "label_sha256": "0f478ede4c8965cd68d61e00454cdc2b860e20434e8a04187e9f5eea9efec9b8",
          "onsets": [
            5499,
            22269,
            39064,
            55842,
            72620,
            89406,
            106184,
            122962,
            139749,
            156527,
            173305,
            190091,
            206878,
            223690,
            240468,
            257237,
            274032,
            290810,
            307631,
            324451
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-15/block_5/sub-15_20190110_block_5_main_eeg.gdf",
          "gdf_sha256": "c53680963d45b73cf9bbc3d0c32ac58e5f884e4cd1f66fd9e7ccd7a8b4dd84b2",
          "labels": "sourcedata/offline/sub-15/block_5/trainlabels.mat",
          "label_sha256": "9e9099ac7de9e8749e4743fb554f38f10b1681081464bbde1f0115885841499c",
          "onsets": [
            5482,
            22268,
            39046,
            55824,
            72602,
            89380,
            106166,
            122944,
            139722,
            156509,
            173313,
            190107,
            206885,
            223663,
            240450,
            257228,
            274006,
            290826,
            307647,
            324468
          ]
        }
      ]
    },
    {
      "subject": 16,
      "file": "data/processed/sub-16.npz",
      "sha256": "a9baaf9ce5d967652f4c0a23b78ee37dbe189607a45f359b93971d8dd83a0d04",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-16/block_1/sub-16_20190110_block_1_main_eeg.gdf",
          "gdf_sha256": "7c0a18281003df864e6c963c3f05c6fdf35d461d49b66a885d6530d6226d1c03",
          "labels": "sourcedata/offline/sub-16/block_1/trainlabels.mat",
          "label_sha256": "2c40ae87f06f049f42445c9643169ab71000b412e39e1f50adcf480d4924edca",
          "onsets": [
            5694,
            22480,
            39258,
            56045,
            72823,
            89601,
            106396,
            124266,
            141053,
            157831,
            174609,
            191395,
            208224,
            225019,
            241814,
            258592,
            275370,
            292191,
            309012,
            325832
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-16/block_2/sub-16_20190110_block_2_main_eeg.gdf",
          "gdf_sha256": "9d4df1eab8ffe2154bcb4cdc90e1a926f86e0d57e40d8c3a6d9fddffcb4b1213",
          "labels": "sourcedata/offline/sub-16/block_2/trainlabels.mat",
          "label_sha256": "2550a91b30dec36044e419ab536159fe70c4f5283a2620e4a5aa5a3a6dc91864",
          "onsets": [
            5634,
            22412,
            39181,
            55976,
            72763,
            89583,
            106361,
            123139,
            139926,
            156738,
            173507,
            190285,
            207080,
            223858,
            240679,
            257457,
            274235,
            291056,
            307876,
            324705
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-16/block_3/sub-16_20190110_block_3_main_eeg.gdf",
          "gdf_sha256": "a7d196bf89a126f4cc3d45d02955d060487492e04e08b3036f547fa8bb586ae7",
          "labels": "sourcedata/offline/sub-16/block_3/trainlabels.mat",
          "label_sha256": "57724ae0c3d6893a9d5db48de418fce969ace167e5458fd7f3c46db791d6fc28",
          "onsets": [
            5635,
            22413,
            39268,
            56063,
            72841,
            89619,
            106396,
            123183,
            139961,
            156739,
            173525,
            190303,
            207116,
            223893,
            240714,
            257492,
            274279,
            291091,
            307903,
            324689
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-16/block_4/sub-16_20190110_block_4_main_eeg.gdf",
          "gdf_sha256": "348cf32a9ccd8eb0a994a82a506b3bb71d78c1199db93f59c485373f75019e0a",
          "labels": "sourcedata/offline/sub-16/block_4/trainlabels.mat",
          "label_sha256": "b241dc8765ec82a1d245cdf4c79b5bb49ca99fe3710fc472a140071bcd1e8757",
          "onsets": [
            5573,
            22351,
            39120,
            55915,
            72693,
            89471,
            106258,
            123036,
            139814,
            156600,
            173404,
            190199,
            206977,
            223755,
            240541,
            257319,
            274097,
            290918,
            307696,
            324516
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-16/block_5/sub-16_20190110_block_5_main_eeg.gdf",
          "gdf_sha256": "04d403c9788d1df0ff5e54b942ebbceb5527f4316123968e4ab4020c66ddf7e0",
          "labels": "sourcedata/offline/sub-16/block_5/trainlabels.mat",
          "label_sha256": "6e73a8f1338af71d392896616a8d45486b2cf8a42cfcdfb82a4675cdc4942979",
          "onsets": [
            5575,
            22344,
            39140,
            55926,
            72704,
            89491,
            106268,
            123047,
            139859,
            156645,
            173432,
            190210,
            207022,
            223800,
            240578,
            257390,
            274176,
            290988,
            307809,
            324638
          ]
        }
      ]
    },
    {
      "subject": 17,
      "file": "data/processed/sub-17.npz",
      "sha256": "bc50d90859ca2e39d68132fc9883d65da4a46c90065b7108d3f553ec57219b78",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-17/block_1/sub-17_20190110_block_1_main_eeg.gdf",
          "gdf_sha256": "765d786900b1196c5aa662132b7f6a169c227b61767cba24e04e1012f6c61171",
          "labels": "sourcedata/offline/sub-17/block_1/trainlabels.mat",
          "label_sha256": "aad00853bcc6b49340094eabf165efe1bbe8257e1cece1a98c13b682266f3e12",
          "onsets": [
            5619,
            22397,
            39166,
            55953,
            72731,
            89517,
            106304,
            123081,
            139859,
            156646,
            173424,
            190245,
            207022,
            223801,
            240587,
            257365,
            274143,
            290964,
            307784,
            324605
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-17/block_2/sub-17_20190110_block_2_main_eeg.gdf",
          "gdf_sha256": "c45d530a95599ce169ec938aaf8d0f62f3cac821c363144d60f0a5b62655d794",
          "labels": "sourcedata/offline/sub-17/block_2/trainlabels.mat",
          "label_sha256": "1cd66da0c8bdcda238610c4c5face3c3f12c8cb79885aaea83d74cd63d58051a",
          "onsets": [
            5520,
            22306,
            39084,
            55871,
            72649,
            89427,
            106213,
            122991,
            139769,
            156556,
            173359,
            190146,
            206924,
            223702,
            240488,
            257266,
            274044,
            290865,
            307685,
            324506
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-17/block_3/sub-17_20190110_block_3_main_eeg.gdf",
          "gdf_sha256": "5658d09cda8c24ef9a04201bd34d04c0672a95b2995c1bb113eff2ffd9fe4305",
          "labels": "sourcedata/offline/sub-17/block_3/trainlabels.mat",
          "label_sha256": "5a43819ce363d39f1e2974dc1332a0f6d44f112f1b6fabee841d26cf1673f9a0",
          "onsets": [
            5484,
            22262,
            39040,
            55826,
            72604,
            89382,
            106160,
            122946,
            139724,
            156494,
            173289,
            190067,
            206845,
            223631,
            240409,
            257187,
            273974,
            290794,
            307598,
            324384
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-17/block_4/sub-17_20190110_block_4_main_eeg.gdf",
          "gdf_sha256": "40d890b50e4800a7c31f2080298fe7ee19763fa2381396517e8994231cdab5d5",
          "labels": "sourcedata/offline/sub-17/block_4/trainlabels.mat",
          "label_sha256": "fe58e14d61693077a2b5be85379a00ad1bf58b1e62c67d2703893ed09b206caf",
          "onsets": [
            5557,
            22344,
            39122,
            55900,
            72686,
            89473,
            106251,
            123037,
            139892,
            156670,
            173448,
            190234,
            207055,
            223833,
            240645,
            257423,
            274201,
            291021,
            307842,
            324663
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-17/block_5/sub-17_20190110_block_5_main_eeg.gdf",
          "gdf_sha256": "577cc20c664dba346bf334f2b39af21a3c6bf94cf6c12f0114f946a5067d09e9",
          "labels": "sourcedata/offline/sub-17/block_5/trainlabels.mat",
          "label_sha256": "7c1fa6f1f30d130162701f2a40d9685622cbaf1f770dedf50559dd1dcb28f35e",
          "onsets": [
            5478,
            22256,
            39034,
            55820,
            72598,
            89376,
            106145,
            122940,
            139718,
            156573,
            173360,
            190138,
            206916,
            223702,
            240480,
            257258,
            274044,
            290848,
            307635,
            324464
          ]
        }
      ]
    },
    {
      "subject": 18,
      "file": "data/processed/sub-18.npz",
      "sha256": "2e76c8d00bbd0187f2110e0e50e18e8c26d6ff2d70772325b1d1d68f8aad365a",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-18/block_1/sub-18_20190117_block_1_main_eeg.gdf",
          "gdf_sha256": "cd7375f541f235fff2202406e3e638504e56f371f2c03c3b9ae3bef34a79e5bd",
          "labels": "sourcedata/offline/sub-18/block_1/trainlabels.mat",
          "label_sha256": "ca176b7e65b02c6d08c0a4ad0c35732d052f449938d22462a322c5689cb514e8",
          "onsets": [
            5581,
            22368,
            39154,
            55932,
            72710,
            89488,
            106275,
            123087,
            139865,
            156643,
            173497,
            190284,
            207113,
            223908,
            240703,
            257481,
            274259,
            291080,
            307900,
            324721
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-18/block_2/sub-18_20190117_block_2_main_eeg.gdf",
          "gdf_sha256": "1f7cb05b327a3b61f9c6ec7a478f84cef4bcad407e129fdcfe431740c2d38365",
          "labels": "sourcedata/offline/sub-18/block_2/trainlabels.mat",
          "label_sha256": "33ef17bdcbb3eaa52d9a8cba7827160a0e571a7ec02b58bc289c74b7e6d4d018",
          "onsets": [
            5556,
            22334,
            39120,
            55898,
            72676,
            89446,
            106241,
            123019,
            139797,
            156592,
            173404,
            190182,
            206960,
            223738,
            240524,
            257345,
            274123,
            290943,
            307764,
            324585
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-18/block_3/sub-18_20190117_block_3_main_eeg.gdf",
          "gdf_sha256": "b489078a62d8c624736cfe40d5bc9b62e2cb9a3a64e4bea2ece959fc51b3b2be",
          "labels": "sourcedata/offline/sub-18/block_3/trainlabels.mat",
          "label_sha256": "d941c6bb9b19989fe4736d549365218764b143e337097bf367b47a7899443307",
          "onsets": [
            5696,
            22474,
            39261,
            56039,
            72808,
            89595,
            106381,
            123159,
            139937,
            156724,
            173501,
            190271,
            207066,
            223844,
            240622,
            257408,
            274186,
            291007,
            307828,
            324648
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-18/block_4/sub-18_20190117_block_4_main_eeg.gdf",
          "gdf_sha256": "8ae58cc024f33f520ff58b957c95641659f1a31f7dd683898e920731bcf55e47",
          "labels": "sourcedata/offline/sub-18/block_4/trainlabels.mat",
          "label_sha256": "acc93c8fc8a565c65be3a094f43158f3333c7c1a68bf0a490392e4a814206211",
          "onsets": [
            5590,
            22359,
            39155,
            55932,
            72719,
            89505,
            106283,
            123095,
            139882,
            156660,
            173446,
            190259,
            207037,
            223814,
            240584,
            257379,
            274199,
            291003,
            307790,
            324619
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-18/block_5/sub-18_20190117_block_5_main_eeg.gdf",
          "gdf_sha256": "a7e94804ffedcc93f43376c4e81f2b5f142f9c33b5f7a6ca75d116700732957e",
          "labels": "sourcedata/offline/sub-18/block_5/trainlabels.mat",
          "label_sha256": "ce7137b08542f55d26ed44953497722cf0e086140e2aaba33f753453b2a1eaae",
          "onsets": [
            5668,
            22446,
            39232,
            56019,
            72797,
            89575,
            106361,
            123139,
            139917,
            156687,
            173473,
            190251,
            207029,
            223816,
            240594,
            257414,
            274192,
            291013,
            307833,
            324654
          ]
        }
      ]
    },
    {
      "subject": 19,
      "file": "data/processed/sub-19.npz",
      "sha256": "3a4e41182e55cca49c991f53ac850e1f7c261cf020447b64220921ff62b4cf6c",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-19/block_1/sub-19_20190117_block_1_main_eeg.gdf",
          "gdf_sha256": "fac56fbb081faa14c876a909b469829ef8b01f4b6a2b167993146d728d3b6595",
          "labels": "sourcedata/offline/sub-19/block_1/trainlabels.mat",
          "label_sha256": "8dfa9c8f7462031983fcca50c9c989575c9e96dabf7206b315eafd654336bffe",
          "onsets": [
            5576,
            22345,
            39140,
            55918,
            72696,
            89483,
            106338,
            123116,
            139902,
            156714,
            173509,
            190321,
            207125,
            223920,
            240740,
            257544,
            274331,
            291160,
            307963,
            324792
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-19/block_2/sub-19_20190117_block_2_main_eeg.gdf",
          "gdf_sha256": "d34879886247ec28c966921eea79b97487689039772e283bb40d4b6c808a0d9b",
          "labels": "sourcedata/offline/sub-19/block_2/trainlabels.mat",
          "label_sha256": "ee5c398a8c99255ec7a09120bcba2983ecb3f48e6b81b79ea4e28692c7663922",
          "onsets": [
            5570,
            22348,
            39117,
            55913,
            72690,
            89468,
            106264,
            123041,
            139819,
            156632,
            173409,
            190196,
            206982,
            223795,
            240615,
            257393,
            274171,
            290992,
            307812,
            324633
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-19/block_3/sub-19_20190117_block_3_main_eeg.gdf",
          "gdf_sha256": "c9af6922d6607990f5046f1452055a0f201ac13399df71b1e1aff6022d65b0f6",
          "labels": "sourcedata/offline/sub-19/block_3/trainlabels.mat",
          "label_sha256": "988dcd6e2e3f2dcb91e903a11cc9f6cfc0ea13b06dcc08881cd924c341b26d66",
          "onsets": [
            5520,
            22290,
            39076,
            55863,
            72632,
            89427,
            106205,
            122983,
            139770,
            156548,
            173325,
            190112,
            206890,
            223668,
            240454,
            257232,
            274010,
            290831,
            307652,
            324472
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-19/block_4/sub-19_20190117_block_4_main_eeg.gdf",
          "gdf_sha256": "8d6ec1c071a3470a54b89465abdc7d5fa6d06a903159f05691a1606c4d600139",
          "labels": "sourcedata/offline/sub-19/block_4/trainlabels.mat",
          "label_sha256": "dde52e3e0a917f8f3b3bbac087eedb3051062cca9e65b69be2c6ef5a0e01b1a8",
          "onsets": [
            5544,
            22314,
            39109,
            55887,
            72665,
            89451,
            106229,
            123007,
            139794,
            156572,
            173350,
            190145,
            206948,
            223735,
            240513,
            257291,
            274077,
            290889,
            307701,
            324531
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-19/block_5/sub-19_20190117_block_5_main_eeg.gdf",
          "gdf_sha256": "c9e3899920be534e0a3d70dc7331b799837ac4ef25efed1d6e53fe68e04e4309",
          "labels": "sourcedata/offline/sub-19/block_5/trainlabels.mat",
          "label_sha256": "d5d891df19dcace93a2f10c08e335dfec1ddd4c63966b2d78ed99201be1f45c1",
          "onsets": [
            5667,
            22437,
            39232,
            56086,
            72856,
            89651,
            106429,
            123215,
            140002,
            156780,
            173558,
            190344,
            207122,
            223900,
            240687,
            257482,
            274277,
            291089,
            307909,
            324730
          ]
        }
      ]
    },
    {
      "subject": 20,
      "file": "data/processed/sub-20.npz",
      "sha256": "6556f97e2c9d9bbf5e2f3867e8e613756f1999b458bcba5491b78e5215c718b3",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-20/block_1/sub-20_20190118_block_1_main_eeg.gdf",
          "gdf_sha256": "8ba3577466a2034f0b333c0c9d1fc5d004c0e19d3268e84ddf99aadee8b10d8e",
          "labels": "sourcedata/offline/sub-20/block_1/trainlabels.mat",
          "label_sha256": "ac4ee8a49d073fa685667a066b5c7768da65bff49dd4531f944f15b25cecb91a",
          "onsets": [
            5690,
            22468,
            39246,
            56033,
            72811,
            89589,
            106375,
            123162,
            139974,
            156752,
            173530,
            190316,
            207094,
            223872,
            240659,
            257471,
            274257,
            291078,
            307890,
            324719
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-20/block_2/sub-20_20190118_block_2_main_eeg.gdf",
          "gdf_sha256": "c427f26586444d2baccba3ebb270aa472557515cd4e824cda340c0b75661149b",
          "labels": "sourcedata/offline/sub-20/block_2/trainlabels.mat",
          "label_sha256": "590a004a9952d77678c8ec8d7b1bf58dadf5256588946527a83267bbe28d5cf8",
          "onsets": [
            5688,
            22457,
            39252,
            56030,
            72800,
            89595,
            106373,
            123151,
            139937,
            156741,
            173536,
            190314,
            207092,
            223878,
            240699,
            257477,
            274255,
            291075,
            307973,
            324794
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-20/block_3/sub-20_20190118_block_3_main_eeg.gdf",
          "gdf_sha256": "6fb42325e85a5c3780effa08900735a564d00c1526ac30bd0d3cb58d99eb11b8",
          "labels": "sourcedata/offline/sub-20/block_3/trainlabels.mat",
          "label_sha256": "8f73a6482fc46068d19684c6f24774325dd65c026970b5d50a01cca24ffe74f9",
          "onsets": [
            5630,
            22417,
            39203,
            55998,
            72793,
            89571,
            106341,
            123136,
            139914,
            156692,
            173478,
            190256,
            207034,
            223821,
            240599,
            257377,
            274146,
            290967,
            307796,
            324617
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-20/block_4/sub-20_20190118_block_4_main_eeg.gdf",
          "gdf_sha256": "8ad9b71b3a466baf4dc2f063f0fbff41f156a665db221eb24ac16e238c8dc185",
          "labels": "sourcedata/offline/sub-20/block_4/trainlabels.mat",
          "label_sha256": "35e96e0c7d706c37b9bd466a2723ddfb1e04f6b0b9b74dfd475f49f1842e359c",
          "onsets": [
            5673,
            22451,
            39237,
            56015,
            72784,
            89580,
            106357,
            123135,
            139922,
            156700,
            173478,
            190273,
            207068,
            223863,
            240641,
            257419,
            274205,
            291009,
            307795,
            324625
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-20/block_5/sub-20_20190118_block_5_main_eeg.gdf",
          "gdf_sha256": "af7d7521342d699702795a9993b169cbd3961b5ce68b55a2762432d595bc373a",
          "labels": "sourcedata/offline/sub-20/block_5/trainlabels.mat",
          "label_sha256": "51a57561b8bc2d77c6cf80b6b4f654183207700744be3ad969feb09a74f95b15",
          "onsets": [
            5629,
            22415,
            39193,
            55971,
            72741,
            89536,
            106314,
            123100,
            139887,
            156665,
            173443,
            190229,
            207041,
            223845,
            240640,
            257418,
            274204,
            291025,
            307846,
            324658
          ]
        }
      ]
    },
    {
      "subject": 21,
      "file": "data/processed/sub-21.npz",
      "sha256": "1bcbf2a5667333d5ea2effddb47cb978b59fff309507c8a8e5e81bf58fd890cc",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-21/block_1/sub-21_20190118_block_1_main_eeg.gdf",
          "gdf_sha256": "8c80231d7ecc2ab3cd1d7cbed5071c717e15d407e3441f0d0c88df7710562c1f",
          "labels": "sourcedata/offline/sub-21/block_1/trainlabels.mat",
          "label_sha256": "b5eae26c41c7add36a12d89674fa617354a832f0f0f619b1891bc92f0efb43d8",
          "onsets": [
            5635,
            22421,
            39199,
            55977,
            72764,
            89542,
            106320,
            123106,
            139884,
            156662,
            173525,
            190303,
            207081,
            223868,
            240646,
            257424,
            274244,
            291065,
            307886,
            324689
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-21/block_2/sub-21_20190118_block_2_main_eeg.gdf",
          "gdf_sha256": "fec9b07c02054362b5753b8a45a505be896399cd23046641312d7ea12939c014",
          "labels": "sourcedata/offline/sub-21/block_2/trainlabels.mat",
          "label_sha256": "977df99401f4c74bfe6540aefaf215c6eaf9f340c96858959346f6fbade294d9",
          "onsets": [
            5547,
            22334,
            39120,
            55898,
            72685,
            89463,
            106241,
            123019,
            139797,
            156575,
            173353,
            190139,
            206917,
            223695,
            240482,
            257260,
            274038,
            290858,
            307679,
            324499
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-21/block_3/sub-21_20190118_block_3_main_eeg.gdf",
          "gdf_sha256": "cdea57cd63a25abe7046aa4d5cec16d27e80d46b84aaa63de61d3029ac26152f",
          "labels": "sourcedata/offline/sub-21/block_3/trainlabels.mat",
          "label_sha256": "a9f177fd0e17e608522f986353dd91516d2a677fcd780c0a196a46b47234d876",
          "onsets": [
            5641,
            22436,
            39214,
            56001,
            72787,
            89565,
            106343,
            123121,
            139908,
            156686,
            173464,
            190267,
            207139,
            223917,
            240695,
            257481,
            274268,
            291080,
            307884,
            324704
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-21/block_4/sub-21_20190118_block_4_main_eeg.gdf",
          "gdf_sha256": "4d353962ee9dda7961e9777ae783e1b377e5f313d2ebd0e1d6340b664a770739",
          "labels": "sourcedata/offline/sub-21/block_4/trainlabels.mat",
          "label_sha256": "727b3fa8f84b54bdaec7347f6c59f8d2a70eb39c110cbdc2dbb67f50f660900c",
          "onsets": [
            5563,
            22341,
            39119,
            55905,
            72683,
            89470,
            106248,
            123026,
            139804,
            156590,
            173368,
            190146,
            206933,
            223719,
            240531,
            257309,
            274087,
            290908,
            307729,
            324549
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-21/block_5/sub-21_20190118_block_5_main_eeg.gdf",
          "gdf_sha256": "1e6c4505bd119875b598673bdc8379324138922e6609b814d028f8460dbe8df1",
          "labels": "sourcedata/offline/sub-21/block_5/trainlabels.mat",
          "label_sha256": "76a3496c42da29db74855df7fea8d3fac6dd0e3ece6c170a6cbe04ed26fcd2f4",
          "onsets": [
            5543,
            22312,
            39107,
            55894,
            72672,
            89458,
            106236,
            123014,
            139801,
            156595,
            173391,
            190169,
            207015,
            223810,
            240613,
            257408,
            274186,
            291007,
            307828,
            324648
          ]
        }
      ]
    },
    {
      "subject": 22,
      "file": "data/processed/sub-22.npz",
      "sha256": "b083559e921c3655f33979216a19603f6dc16fa67e65a735da0ec183008bf7af",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-22/block_1/sub-22_20190118_block_1_main_eeg.gdf",
          "gdf_sha256": "ca6fa8aaf16ac0417bb8fd89918bd4215f0fecc0eec560b3702b28fb182b7bf0",
          "labels": "sourcedata/offline/sub-22/block_1/trainlabels.mat",
          "label_sha256": "36646af74ec358c7ee5ff30b712cad7d2976e896e0111dda24910889c80e5792",
          "onsets": [
            5511,
            22281,
            39076,
            55854,
            72632,
            89401,
            106196,
            122974,
            139752,
            156547,
            173325,
            190103,
            206890,
            223693,
            240480,
            257266,
            274044,
            290865,
            307685,
            324497
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-22/block_2/sub-22_20190118_block_2_main_eeg.gdf",
          "gdf_sha256": "70c5357d59d3266618e76e2ae07bef8973a40bbcd2712ef8374421d0523ea7a4",
          "labels": "sourcedata/offline/sub-22/block_2/trainlabels.mat",
          "label_sha256": "f2ad1036acd794c6877032afb46798bcfc525f92dc130e59fff986fba46b46f6",
          "onsets": [
            5516,
            22311,
            39089,
            55867,
            72653,
            89431,
            106209,
            122996,
            139774,
            156552,
            173381,
            190159,
            206945,
            223749,
            240536,
            257313,
            274100,
            290904,
            307733,
            324553
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-22/block_3/sub-22_20190118_block_3_main_eeg.gdf",
          "gdf_sha256": "28638b1fe99b7f7e11c9a1194de6d70f2a38c7cbf7f352e5b0ffa5ba5250dc49",
          "labels": "sourcedata/offline/sub-22/block_3/trainlabels.mat",
          "label_sha256": "e5ba39c62fb77d71a15e2278c846c3d4a111aeb0bcf945c7fcf06ad5178bd0c9",
          "onsets": [
            7396,
            24174,
            40969,
            57747,
            74525,
            91312,
            108090,
            124868,
            141654,
            158458,
            175244,
            192022,
            208800,
            225587,
            242390,
            259185,
            275963,
            292784,
            309604,
            326425
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-22/block_4/sub-22_20190118_block_4_main_eeg.gdf",
          "gdf_sha256": "b0b0c26e4dbc11cde7151da7e601a04cd4f6d2ddfbe75b372a388230ebe94ffe",
          "labels": "sourcedata/offline/sub-22/block_4/trainlabels.mat",
          "label_sha256": "2cfcda62b8ed1a8428f12eb0457d07ebc637eb8e85d05e5a23b7ca435524c7f2",
          "onsets": [
            5992,
            22769,
            39565,
            56342,
            73120,
            89898,
            106685,
            123471,
            140249,
            157036,
            173848,
            190626,
            207404,
            224182,
            240968,
            257789,
            274567,
            291388,
            308208,
            325012
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-22/block_5/sub-22_20190118_block_5_main_eeg.gdf",
          "gdf_sha256": "966f8bfe5d15c08431667547f4e675d1c9379e764d1398062fbec9677e77f191",
          "labels": "sourcedata/offline/sub-22/block_5/trainlabels.mat",
          "label_sha256": "0433fe32b2dbf01c52ad18dd6ae8720ead9bf56a1b2e553edecda22316514bbe",
          "onsets": [
            5543,
            22338,
            39116,
            55886,
            72681,
            89459,
            106237,
            123032,
            139810,
            156673,
            173477,
            190254,
            207041,
            223819,
            240597,
            257409,
            274204,
            291016,
            307828,
            324657
          ]
        }
      ]
    },
    {
      "subject": 23,
      "file": "data/processed/sub-23.npz",
      "sha256": "aa08bd84da43ecd86ede1c5c2efb034f0cd227e7d18c9b39bf1c7c28b6214ee7",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-23/block_1/sub-23_20190220_block_1_main_eeg.gdf",
          "gdf_sha256": "f6af12f21fb464b611f55ce2d6b7edc334d213ce94fde226ed21b666e500f137",
          "labels": "sourcedata/offline/sub-23/block_1/trainlabels.mat",
          "label_sha256": "b429ae2d70b3d6442cc9b7f54b61249d693c3db4f1b2f0a177cc04ff5f0d974e",
          "onsets": [
            5717,
            22503,
            39281,
            56059,
            72846,
            89623,
            106402,
            123180,
            139966,
            156744,
            173522,
            190309,
            207086,
            223864,
            240651,
            257463,
            274241,
            291070,
            307874,
            324694
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-23/block_2/sub-23_20190220_block_2_main_eeg.gdf",
          "gdf_sha256": "89e5affbfeeff740f99351220f4b617210516b08f3c710078068e092f8b1834e",
          "labels": "sourcedata/offline/sub-23/block_2/trainlabels.mat",
          "label_sha256": "187a12915b138f23ecf3a1f5d94e69f22885c26d005facaa8574aa3244dbde91",
          "onsets": [
            5565,
            22343,
            39121,
            55907,
            72685,
            89463,
            106250,
            123028,
            139805,
            156592,
            173370,
            190148,
            206934,
            223712,
            240490,
            257277,
            274080,
            290910,
            307730,
            324551
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-23/block_3/sub-23_20190220_block_3_main_eeg.gdf",
          "gdf_sha256": "86656bb3ba4702fcfd6db578fdad064db5723c634a22f22b0941d258e56a1193",
          "labels": "sourcedata/offline/sub-23/block_3/trainlabels.mat",
          "label_sha256": "71d0b1b1e244db3af8b8d05a53b606e40d2eb8bb79380532129792f9a5a59821",
          "onsets": [
            5555,
            22333,
            39111,
            55897,
            72675,
            89453,
            106240,
            123018,
            139796,
            156574,
            173360,
            190181,
            206959,
            223745,
            240557,
            257335,
            274156,
            290977,
            307797,
            324618
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-23/block_4/sub-23_20190220_block_4_main_eeg.gdf",
          "gdf_sha256": "e5593892dea6cf88af4d40eef2b8547c40090a3a709eaba6b73e2ac65df6d210",
          "labels": "sourcedata/offline/sub-23/block_4/trainlabels.mat",
          "label_sha256": "1fa047425205e1d4254d0818dadc9e32846a12df0d969d894a24fa1d9570bee9",
          "onsets": [
            5600,
            22378,
            39156,
            55943,
            72721,
            89499,
            106268,
            123063,
            139841,
            156619,
            173405,
            190226,
            207004,
            223782,
            240568,
            257355,
            274227,
            291039,
            307860,
            324680
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-23/block_5/sub-23_20190220_block_5_main_eeg.gdf",
          "gdf_sha256": "0e6afb8de3fa33553e6870b011234e8156d2ef8bd8b3fd7178cbb58c431bc9ad",
          "labels": "sourcedata/offline/sub-23/block_5/trainlabels.mat",
          "label_sha256": "070087a005333f5a82c3014f5c734563458e7e03259ee3e001644ebd2a5b9386",
          "onsets": [
            5729,
            22498,
            39293,
            56071,
            72849,
            89627,
            106414,
            123192,
            139961,
            156756,
            173534,
            190312,
            207098,
            223876,
            240646,
            257441,
            274253,
            291065,
            307894,
            324715
          ]
        }
      ]
    },
    {
      "subject": 24,
      "file": "data/processed/sub-24.npz",
      "sha256": "ba803c918519b5fd7ba4c56c0988ea9d97ea600525d98ce0c1c81ccaad246bf2",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-24/block_1/sub-24_20190222_block_1_main_eeg.gdf",
          "gdf_sha256": "df41c953b65568b2b743dce944e8f95844d42928b80d0d9c0d108d818c58c84f",
          "labels": "sourcedata/offline/sub-24/block_1/trainlabels.mat",
          "label_sha256": "c8a50d890daa7c8ac1b3a01ce2926025f7bea5a58e1f851a266af1dc9295a116",
          "onsets": [
            5676,
            22454,
            39223,
            56018,
            72805,
            89617,
            106395,
            123173,
            139959,
            156737,
            173524,
            190336,
            207114,
            223900,
            240678,
            257465,
            274277,
            291098,
            307927,
            324747
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-24/block_2/sub-24_20190222_block_2_main_eeg.gdf",
          "gdf_sha256": "2f7484892b9f66076fb18f171cc81608b4328b85252c407aacb83be4144594f2",
          "labels": "sourcedata/offline/sub-24/block_2/trainlabels.mat",
          "label_sha256": "1d2f7f864f8b29b44c039bd52ae43078bc24fdd66b205b320654fedbd244f3ae",
          "onsets": [
            5741,
            22519,
            39306,
            56084,
            72853,
            89648,
            106426,
            123196,
            139982,
            156760,
            173538,
            190333,
            207111,
            223889,
            240710,
            257488,
            274274,
            291095,
            307898,
            324719
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-24/block_3/sub-24_20190222_block_3_main_eeg.gdf",
          "gdf_sha256": "8cf3af1e8b2fbeba36bd053fed672670a1a6d24d048c976597e66d9da6554c71",
          "labels": "sourcedata/offline/sub-24/block_3/trainlabels.mat",
          "label_sha256": "3f1cbafb0e91accd9989f53e0b4cbbdef8c3055b613ccb6e9155d44c3e854720",
          "onsets": [
            5590,
            22368,
            39138,
            55933,
            72711,
            89557,
            106343,
            123130,
            139899,
            156694,
            173506,
            190301,
            207097,
            223892,
            240670,
            257448,
            274234,
            291055,
            307858,
            324645
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-24/block_4/sub-24_20190222_block_4_main_eeg.gdf",
          "gdf_sha256": "c3be2926e215277153e9f0480610ba80b6afe4fb271a5f41899d700163ab05e8",
          "labels": "sourcedata/offline/sub-24/block_4/trainlabels.mat",
          "label_sha256": "5155c4e6da9504927d14d4a532d0fff5f588ff7ff1d2defc34d9d45b3c42f8f7",
          "onsets": [
            5603,
            22389,
            39167,
            56022,
            72817,
            89629,
            106407,
            123185,
            139971,
            156749,
            173527,
            190305,
            207092,
            223870,
            240648,
            257434,
            274212,
            291033,
            307853,
            324674
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-24/block_5/sub-24_20190222_block_5_main_eeg.gdf",
          "gdf_sha256": "06ef6c12df14c219b3b5d5cbce98516bebed3f7f4dddf8a12e224e92af762249",
          "labels": "sourcedata/offline/sub-24/block_5/trainlabels.mat",
          "label_sha256": "5078b6fa2db4cc386bc3e8992d11ca5bc8a14460c36d922d7e4b812bece88130",
          "onsets": [
            5700,
            22495,
            39273,
            56042,
            72837,
            89658,
            106444,
            123222,
            140000,
            156787,
            173565,
            190343,
            207129,
            223941,
            240728,
            257548,
            274360,
            291181,
            307993,
            324822
          ]
        }
      ]
    },
    {
      "subject": 25,
      "file": "data/processed/sub-25.npz",
      "sha256": "c7f871c9f3ff3a3aeed0eb1a99c7d1345f8f9cb56b2f4558c251958cfa1ad5d6",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-25/block_1/sub-25_20190225_block_1_main_eeg.gdf",
          "gdf_sha256": "5690e565bb122f2294b0edd4f4fac27a59a4d890e5d5d85f155878aeba7740b4",
          "labels": "sourcedata/offline/sub-25/block_1/trainlabels.mat",
          "label_sha256": "b0921d455b2254fd387ff26f47c380d78af2c38f6f0c2a883fb91e780ffb6743",
          "onsets": [
            5631,
            22426,
            39204,
            55982,
            72769,
            89581,
            106359,
            123137,
            139992,
            156778,
            173556,
            190334,
            207129,
            223950,
            240745,
            257531,
            274309,
            291096,
            307908,
            324737
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-25/block_2/sub-25_20190225_block_2_main_eeg.gdf",
          "gdf_sha256": "e508347d8e62bf48a9dd3243815f659a382387d8a316c39f443a7f4d8edfeac0",
          "labels": "sourcedata/offline/sub-25/block_2/trainlabels.mat",
          "label_sha256": "01e8a4f2f9118fd22bcde404ba3a6998fd200c022136f3b7d1ca6fb970d66f88",
          "onsets": [
            5704,
            22491,
            39277,
            56055,
            72833,
            89620,
            106398,
            123176,
            139962,
            156766,
            173552,
            190330,
            207108,
            223895,
            240681,
            257502,
            274322,
            291143,
            307938,
            324759
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-25/block_3/sub-25_20190225_block_3_main_eeg.gdf",
          "gdf_sha256": "c4e83ba895a22c811f0b692ae48eb3a76ee301f55201c937474807ab560435e2",
          "labels": "sourcedata/offline/sub-25/block_3/trainlabels.mat",
          "label_sha256": "ffc0ff21bfbfc9fcc4282e4a78fb2bdeeb89bd771f775198580cd57cae6b3ee2",
          "onsets": [
            5651,
            22428,
            39206,
            55993,
            72779,
            89600,
            106378,
            123156,
            139943,
            156755,
            173541,
            190353,
            207131,
            223909,
            240696,
            257508,
            274294,
            291115,
            307918,
            324739
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-25/block_4/sub-25_20190225_block_4_main_eeg.gdf",
          "gdf_sha256": "f60f07dd8cfba8367188752eb4932cfca3b2a328ab74952ed80719307e5c7636",
          "labels": "sourcedata/offline/sub-25/block_4/trainlabels.mat",
          "label_sha256": "c46140ef03c5f1f378c52c110c2b6bbf121b34b87ebd712dd397e7a7c88cc365",
          "onsets": [
            5611,
            22398,
            39176,
            55945,
            72740,
            89510,
            106288,
            123083,
            139861,
            156639,
            173425,
            190203,
            206981,
            223768,
            240546,
            257366,
            274144,
            290965,
            307786,
            324597
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-25/block_5/sub-25_20190225_block_5_main_eeg.gdf",
          "gdf_sha256": "8ae1b745fb7913e6dfefc94f04dbc6854d44e8772044dd69fd35c10b524febc9",
          "labels": "sourcedata/offline/sub-25/block_5/trainlabels.mat",
          "label_sha256": "bb35a9ddd89bc57d1168d24f3165c6512ba356bbb81197b2a1ee5badefc65815",
          "onsets": [
            5659,
            22446,
            39224,
            55993,
            72788,
            89575,
            106353,
            123156,
            139943,
            156729,
            173507,
            190285,
            207072,
            223850,
            240628,
            257414,
            274269,
            291089,
            307910,
            324714
          ]
        }
      ]
    },
    {
      "subject": 26,
      "file": "data/processed/sub-26.npz",
      "sha256": "f709e8f8d1f6d9fbcd7b4ed3a68fbdc469fe45d37d4c34b434bb970b91dd3c4d",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-26/block_1/sub-26_20190301_block_1_main_eeg.gdf",
          "gdf_sha256": "6828c21676abf527c2ef71bee244b28525f93937eb2d5043b627664a2e43e049",
          "labels": "sourcedata/offline/sub-26/block_1/trainlabels.mat",
          "label_sha256": "714cb56ea865251b6beb23e3331f298250c34676cb95a4f038fd37d6c0960be4",
          "onsets": [
            5750,
            22537,
            39315,
            56161,
            72956,
            89734,
            106512,
            123298,
            140076,
            156854,
            173641,
            190427,
            207205,
            224017,
            240795,
            257616,
            274394,
            291215,
            308035,
            324856
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-26/block_2/sub-26_20190301_block_2_main_eeg.gdf",
          "gdf_sha256": "748a75071a06ed6ef52b16cc462bd7762e824e895e3d97070afdd4b89761699a",
          "labels": "sourcedata/offline/sub-26/block_2/trainlabels.mat",
          "label_sha256": "cfa399d6f2fb15d07350df8f7b53fda06371cc9f1e942d0a2642fc018099dc11",
          "onsets": [
            5633,
            22420,
            39198,
            55967,
            72762,
            89540,
            106318,
            123105,
            139968,
            156780,
            173601,
            190379,
            207157,
            223943,
            240730,
            257542,
            274354,
            291166,
            307995,
            324816
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-26/block_3/sub-26_20190301_block_3_main_eeg.gdf",
          "gdf_sha256": "567adda794a2cf11f0c572be945be9bd401fbb3d984d4f7234c31052c9d6755d",
          "labels": "sourcedata/offline/sub-26/block_3/trainlabels.mat",
          "label_sha256": "0e72b06ac49b8dc9155a2c2c395f7027fabbf9005ca5f8b820b833bbd47c653b",
          "onsets": [
            5662,
            22457,
            39235,
            56022,
            72808,
            89603,
            106398,
            123176,
            139954,
            156749,
            173553,
            190339,
            207117,
            223895,
            240682,
            257502,
            274306,
            291135,
            307956,
            324776
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-26/block_4/sub-26_20190301_block_4_main_eeg.gdf",
          "gdf_sha256": "c7d66f9a9a146b5e0be1729a76c413e93c0b4189131d4d9e9e9523d631757f2a",
          "labels": "sourcedata/offline/sub-26/block_4/trainlabels.mat",
          "label_sha256": "26bac0dd66cd3fedf95f6f41427df8072575d645bc1054e2d411f7da82768c88",
          "onsets": [
            5509,
            22304,
            39082,
            55851,
            72646,
            89424,
            106202,
            122997,
            139775,
            156553,
            173340,
            190118,
            206896,
            223708,
            240494,
            257272,
            274093,
            290897,
            307726,
            324546
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-26/block_5/sub-26_20190301_block_5_main_eeg.gdf",
          "gdf_sha256": "84ea846e0eec6bf1b56b8ec92ce072de35cd8eade65ad9363c62d180391037a7",
          "labels": "sourcedata/offline/sub-26/block_5/trainlabels.mat",
          "label_sha256": "1258ca99808f5b0246cf78a2f8602624b66a56d556d25f54a46276786189a389",
          "onsets": [
            5553,
            22331,
            39118,
            55887,
            72682,
            89460,
            106238,
            123025,
            139811,
            156589,
            173410,
            190188,
            206974,
            223786,
            240564,
            257342,
            274129,
            290932,
            307762,
            324582
          ]
        }
      ]
    },
    {
      "subject": 27,
      "file": "data/processed/sub-27.npz",
      "sha256": "6657b1b2a4cd45222e275b8b15e35215b25dbe566e9e40c8ea047ec2feedbf3d",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-27/block_1/sub-27_20190307_block_1_main_eeg.gdf",
          "gdf_sha256": "fdb5d466b96ff24e2e93ac393b40e3d956caf1bbd136957cd557ffdadddb3a17",
          "labels": "sourcedata/offline/sub-27/block_1/trainlabels.mat",
          "label_sha256": "be8ce77af0cd2283e3e1abc9ea80a6fb7bcaf1cf007a8a1cf11433bc85b41fa2",
          "onsets": [
            5603,
            22381,
            39159,
            55954,
            72732,
            89544,
            106322,
            123109,
            139895,
            156690,
            173476,
            190255,
            207041,
            223827,
            240606,
            257383,
            274170,
            290974,
            307803,
            324623
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-27/block_2/sub-27_20190307_block_2_main_eeg.gdf",
          "gdf_sha256": "52abd79cd212c96012e1542a5bfef5325b49b6bf28f67029faade6d9a2d9e68d",
          "labels": "sourcedata/offline/sub-27/block_2/trainlabels.mat",
          "label_sha256": "6ab600f2c1f06d2d4a99cf24665083bb0767b005a4081993d175be41f67323d2",
          "onsets": [
            7382,
            24168,
            40946,
            57724,
            74502,
            91289,
            108067,
            124845,
            141657,
            158452,
            175230,
            192008,
            208829,
            225606,
            242393,
            259171,
            275949,
            292770,
            309590,
            326411
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-27/block_3/sub-27_20190307_block_3_main_eeg.gdf",
          "gdf_sha256": "15fde2530b5382b82ecbe513cd49316909661e2bce4c02ac591c138c296f7fe5",
          "labels": "sourcedata/offline/sub-27/block_3/trainlabels.mat",
          "label_sha256": "0c290b1133396e247635eae7544dd56788527db7117feca361d54170db66d6a4",
          "onsets": [
            5931,
            22709,
            39495,
            56273,
            73051,
            89872,
            106658,
            123462,
            140257,
            157035,
            173813,
            190600,
            207377,
            224164,
            240985,
            257763,
            274549,
            291370,
            308182,
            324994
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-27/block_4/sub-27_20190307_block_4_main_eeg.gdf",
          "gdf_sha256": "4c21b5322d745361159e87a37f64d57715dd2c10ccfdb5705255bd81a58444bc",
          "labels": "sourcedata/offline/sub-27/block_4/trainlabels.mat",
          "label_sha256": "3a9ab7d9bf699fa4720bcd3debb87442684cdc6a9bc16a027767bc9efc2eee41",
          "onsets": [
            5532,
            22310,
            39088,
            55874,
            72652,
            89430,
            106208,
            123003,
            139781,
            156559,
            173346,
            190166,
            206944,
            223722,
            240509,
            257304,
            274090,
            290902,
            307689,
            324518
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-27/block_5/sub-27_20190307_block_5_main_eeg.gdf",
          "gdf_sha256": "e96a48132f869904e54686128170f1b60318d6971210fd43bd7fea9767fd29d1",
          "labels": "sourcedata/offline/sub-27/block_5/trainlabels.mat",
          "label_sha256": "a9da94315592695426f3e960e6b349534df80ba3aaa44c6968de00cd4b52f7ba",
          "onsets": [
            5641,
            22410,
            39205,
            55983,
            72761,
            89547,
            106325,
            123095,
            139941,
            156753,
            173531,
            190318,
            207095,
            223908,
            240686,
            257455,
            274241,
            291071,
            307874,
            324703
          ]
        }
      ]
    },
    {
      "subject": 28,
      "file": "data/processed/sub-28.npz",
      "sha256": "5f1752de9f3c6227bd67e86598c39b0e47f8b3e06cba9bf313326f6d1ffd973d",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-28/block_1/sub-28_20190308_block_1_main_eeg.gdf",
          "gdf_sha256": "d536b5c87cf45e53393a13edf16e1a8390005d4e7e61685e12c0999ae403efcb",
          "labels": "sourcedata/offline/sub-28/block_1/trainlabels.mat",
          "label_sha256": "6dc33ccd0ec30b4d37cdc05b543fd3047ec69cb47e2fdf297f360345bb8b1ad7",
          "onsets": [
            5626,
            22395,
            39190,
            55968,
            72738,
            89533,
            106311,
            123089,
            139875,
            156653,
            173440,
            190226,
            207021,
            223816,
            240594,
            257381,
            274193,
            291013,
            307834,
            324655
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-28/block_2/sub-28_20190308_block_2_main_eeg.gdf",
          "gdf_sha256": "eb0fd1ab846cd96e1fe7d86fb593e1ed3f0b185adc8054b2fc95e4b2eab6ce18",
          "labels": "sourcedata/offline/sub-28/block_2/trainlabels.mat",
          "label_sha256": "2fdb58e110d5ac54b6f28a3710cd98a270cef9c8d5c4174d1b8c65c4b8235428",
          "onsets": [
            5686,
            22473,
            39251,
            56020,
            72807,
            89593,
            106371,
            123158,
            139936,
            156714,
            173500,
            190312,
            207099,
            223877,
            240655,
            257441,
            274219,
            291040,
            307860,
            324664
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-28/block_3/sub-28_20190308_block_3_main_eeg.gdf",
          "gdf_sha256": "79501d8eae8132246a5eaa5f63acdebac50bb31cb7ea83c2a79a18416ee6aac0",
          "labels": "sourcedata/offline/sub-28/block_3/trainlabels.mat",
          "label_sha256": "236d30c6617785e9d33dc148e03ada4cfbdd8fbbeebfad6bf375905adbd2c22c",
          "onsets": [
            5597,
            22366,
            39161,
            55939,
            72708,
            89503,
            106281,
            123059,
            139846,
            156624,
            173402,
            190188,
            206966,
            223744,
            240531,
            257309,
            274087,
            290907,
            307728,
            324548
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-28/block_4/sub-28_20190308_block_4_main_eeg.gdf",
          "gdf_sha256": "2e95a3586ba7507ba808e3a767fb99e7228b9d87c6ff9886ecc281d155e2f743",
          "labels": "sourcedata/offline/sub-28/block_4/trainlabels.mat",
          "label_sha256": "e9557f150c085a2bac33f514d7e41493279de88cb73f30034a2b400b5573ad4d",
          "onsets": [
            5459,
            22237,
            39015,
            55784,
            72579,
            89357,
            106135,
            122922,
            139700,
            156478,
            173264,
            190051,
            206863,
            223641,
            240419,
            257205,
            274069,
            290881,
            307701,
            324522
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-28/block_5/sub-28_20190308_block_5_main_eeg.gdf",
          "gdf_sha256": "2b6a7f699721c7cb3bbe73a76d9d2fd67af16b2088f46c69b0b37fcf070ce6ce",
          "labels": "sourcedata/offline/sub-28/block_5/trainlabels.mat",
          "label_sha256": "e0034ec29695abb35670a55f1042685eed6269c5f297d77e34b4d711cca1c349",
          "onsets": [
            5549,
            22335,
            39113,
            55883,
            72678,
            89456,
            106225,
            123020,
            139875,
            156644,
            173440,
            190218,
            206995,
            223782,
            240560,
            257338,
            274124,
            290936,
            307757,
            324578
          ]
        }
      ]
    },
    {
      "subject": 29,
      "file": "data/processed/sub-29.npz",
      "sha256": "a947073796f78a65ce141361b20ff22eb7a247b293036b81ce687eaa223ff2fe",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-29/block_1/sub-29_20190311_block_1_main_eeg.gdf",
          "gdf_sha256": "37f9a4a781abe1c9300f84494c2fc85e1d0f172bb33a228952e7ad136a7368e2",
          "labels": "sourcedata/offline/sub-29/block_1/trainlabels.mat",
          "label_sha256": "20833bfad9c01251b970adddfb9927ea4218e9a781259d3552b80cd958bae0ad",
          "onsets": [
            5603,
            22380,
            39176,
            55953,
            72731,
            89518,
            106296,
            123074,
            139852,
            156638,
            173416,
            190194,
            206989,
            223810,
            240605,
            257400,
            274178,
            290999,
            307819,
            324623
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-29/block_2/sub-29_20190311_block_2_main_eeg.gdf",
          "gdf_sha256": "7d7be7b10c0e1dd05febe87ef0d114a2d6e18ae09d364dd37ef60f7919caad95",
          "labels": "sourcedata/offline/sub-29/block_2/trainlabels.mat",
          "label_sha256": "2b5bfa1956dc42900644f141ba839c46bedc8ab3a20e143f3a23f8cbc2b8e99c",
          "onsets": [
            5489,
            22275,
            39053,
            55823,
            72618,
            89396,
            106173,
            122960,
            139738,
            156601,
            173388,
            190183,
            206978,
            223756,
            240534,
            257320,
            274098,
            290919,
            307740,
            324552
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-29/block_3/sub-29_20190311_block_3_main_eeg.gdf",
          "gdf_sha256": "c774640f5aab71db9fde3c55bfae09b57fe62e55ef8c3c467a1e91290b3e40a3",
          "labels": "sourcedata/offline/sub-29/block_3/trainlabels.mat",
          "label_sha256": "74996a41ef8c9f616a272d1bece79068b361f83433c318c495fb274f75be17e7",
          "onsets": [
            5532,
            22370,
            39139,
            55926,
            72704,
            89482,
            106268,
            123046,
            139824,
            156611,
            173372,
            190158,
            206953,
            223748,
            240543,
            257321,
            274142,
            290962,
            307766,
            324553
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-29/block_4/sub-29_20190311_block_4_main_eeg.gdf",
          "gdf_sha256": "251d252f7122c4c09ef3195dcaee1d226cd8653915c034749e05f68683a1da08",
          "labels": "sourcedata/offline/sub-29/block_4/trainlabels.mat",
          "label_sha256": "b574220b646b93779a28bc77ca9d0d85bf79ee2e630d9277236b14e826b376d5",
          "onsets": [
            7515,
            24293,
            41071,
            57849,
            74636,
            91414,
            108192,
            124986,
            141799,
            158577,
            175355,
            192141,
            208919,
            225697,
            242484,
            259287,
            276074,
            292886,
            309672,
            326501
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-29/block_5/sub-29_20190311_block_5_main_eeg.gdf",
          "gdf_sha256": "6d8c702e3c002cb378d2dae7b6210936ac003c301578c5d42137c50da2e78f4f",
          "labels": "sourcedata/offline/sub-29/block_5/trainlabels.mat",
          "label_sha256": "2160cd23cd420e2de9263de98e5b1b08f2a53cd26ca452a30adfdc80c93a219f",
          "onsets": [
            5924,
            22702,
            39488,
            56266,
            73036,
            89831,
            106609,
            123387,
            140173,
            156951,
            173729,
            190516,
            207294,
            224072,
            240858,
            257636,
            274457,
            291277,
            308081,
            324867
          ]
        }
      ]
    },
    {
      "subject": 30,
      "file": "data/processed/sub-30.npz",
      "sha256": "f523d02577262262844844f95d1fd470d2b4d255c3db4779f8174cf02731fda9",
      "raw_files": [
        {
          "gdf": "sourcedata/offline/sub-30/block_1/sub-30_20190311_block_1_main_eeg.gdf",
          "gdf_sha256": "ecd3d9176abe21d68a11ac36724f66eeb92bc59f7f42466b073759afe5bf7453",
          "labels": "sourcedata/offline/sub-30/block_1/trainlabels.mat",
          "label_sha256": "c98111798262ce45ce315fe5ed346c8ab92586d785aaf3ad16c06715de266bad",
          "onsets": [
            5633,
            22411,
            39197,
            55983,
            72761,
            89548,
            106360,
            123147,
            139924,
            156737,
            173515,
            190293,
            207079,
            223857,
            240635,
            257422,
            274242,
            291046,
            307832,
            324644
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-30/block_2/sub-30_20190311_block_2_main_eeg.gdf",
          "gdf_sha256": "97527313cfc4c19604925314ac07633f394599374c79e70d772556751fb70847",
          "labels": "sourcedata/offline/sub-30/block_2/trainlabels.mat",
          "label_sha256": "a6830640948526473593a43e9688ae24b9c591011732fa723278bcc8dfe16868",
          "onsets": [
            5653,
            22423,
            39218,
            56004,
            72782,
            89569,
            106364,
            123159,
            139937,
            156706,
            173501,
            190305,
            207100,
            223878,
            240656,
            257451,
            274263,
            291066,
            307896,
            324716
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-30/block_3/sub-30_20190311_block_3_main_eeg.gdf",
          "gdf_sha256": "134e1d02830fc577a13e83ec798c9719282b92cca898817c5b23d9d794159e07",
          "labels": "sourcedata/offline/sub-30/block_3/trainlabels.mat",
          "label_sha256": "a4eef097bd58d3b5d9e8d5778b091dd6d68432d4237efdbbfc60fabb8318115d",
          "onsets": [
            5635,
            22413,
            39199,
            55986,
            72764,
            89542,
            106328,
            123106,
            139953,
            156739,
            173526,
            190338,
            207116,
            223894,
            240680,
            257501,
            274279,
            291099,
            307920,
            324741
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-30/block_4/sub-30_20190311_block_4_main_eeg.gdf",
          "gdf_sha256": "47a979afdaf9c1e945b6d2bb37156bc1c1e11b66a8be71bf2acc3b270f75160d",
          "labels": "sourcedata/offline/sub-30/block_4/trainlabels.mat",
          "label_sha256": "3438582cb87eb13cc3eddb918fbee51cbd416aced33a4bbbfaa221bd02a0b390",
          "onsets": [
            5551,
            22329,
            39107,
            55877,
            72672,
            89450,
            106228,
            123023,
            139801,
            156579,
            173365,
            190143,
            206955,
            223733,
            240511,
            257297,
            274076,
            290896,
            307717,
            324537
          ]
        },
        {
          "gdf": "sourcedata/offline/sub-30/block_5/sub-30_20190311_block_5_main_eeg.gdf",
          "gdf_sha256": "4a24b1133d43a6f8a77b3d7d2ee62628f105902ba57cb61fd1ab28d608634bca",
          "labels": "sourcedata/offline/sub-30/block_5/trainlabels.mat",
          "label_sha256": "c65e9ccc7a893360c9a44e392e121cb0f09ac2bd597fa1941d79a80fed7e212a",
          "onsets": [
            5505,
            22283,
            39146,
            55924,
            72693,
            89489,
            106267,
            123036,
            139831,
            156618,
            173430,
            190207,
            206986,
            223781,
            240558,
            257371,
            274149,
            290969,
            307798,
            324619
          ]
        }
      ]
    }
  ],
  "raw_manifest_sha256": "d61f8ad65428a1a857f506d6c6a4ab40ae653ee8528e81247a6c56bacb934498",
  "prep_sha256": "fb0ad089958075ed114e38b98246914b217bd4ca973cc41a8101c52b162f862c",
  "protocol_sha256": "d3042c2a100b0f9a9443d48e05bf02c572210fb1fbb2f810cd0268d726b4bf12",
  "sfreq": 512,
  "window_samples": 2150,
  "band_hz": [
    1,
    60
  ],
  "channels": [
    "Fpz",
    "T7",
    "O1",
    "POz",
    "Oz",
    "Iz",
    "O2",
    "T8"
  ],
  "alignment": "none stored; support-only EA at prediction",
  "labels": "official trainlabels.mat, official class order",
  "filter_parameters": {
    "mne_version": "1.12.1",
    "method": "fir",
    "phase": "zero",
    "fir_design": "firwin",
    "fir_window": "hamming",
    "l_trans_bandwidth_hz": 1.0,
    "h_trans_bandwidth_hz": 15.0,
    "filter_length_samples": 1691,
    "padding": "reflect_limited",
    "order": "continuous run before cropping",
    "notch": null
  },
  "original_preprocessing_protocol_sha256": "e1dbe42feed5e69f73f4ad253854d8a272400eac65d934cefa633ea29712106e",
  "rerun_note": "Identical raw preprocessing; new evaluation source lock; no old target predictions reused."
}"""

CV100_MANIFEST = r"""{
  "status": "complete",
  "dataset": "CastillosCVEP100",
  "subjects": [
    {
      "subject": 1,
      "file": "data/processed/s01.npz",
      "sha256": "02a097df99c8a62da9cfc69eff1d4d8915f428acc364f97deddce480527fc9db",
      "shape": [
        60,
        8,
        1100
      ],
      "source_set": "4Class-CVEP/P1/P1_mseq100.set",
      "source_set_sha256": "5cb65b16315db6a1eeada82ef087d0c81a57791eb9e083f1efb7bbb2ac29bf81",
      "source_fdt_sha256": "bdbddf5b3a9e090acd812189b8dc3a174eda199e250549ef532c82189ac5c2f7",
      "official_labels": [
        3,
        2,
        4,
        1,
        1,
        2,
        3,
        4,
        4,
        2,
        3,
        1,
        3,
        2,
        4,
        1,
        2,
        1,
        3,
        4,
        3,
        1,
        2,
        4,
        3,
        2,
        1,
        4,
        3,
        4,
        2,
        1,
        4,
        1,
        3,
        2,
        2,
        3,
        4,
        1,
        2,
        1,
        4,
        3,
        3,
        1,
        4,
        2,
        2,
        3,
        1,
        4,
        2,
        4,
        3,
        1,
        1,
        2,
        3,
        4
      ],
      "min_trial_gap_seconds": 3.416
    },
    {
      "subject": 2,
      "file": "data/processed/s02.npz",
      "sha256": "ef79ec65381f1a1bf6b798cf9d2b5f29679cd5b7624fae1f66393e7480926a24",
      "shape": [
        60,
        8,
        1100
      ],
      "source_set": "4Class-CVEP/P2/P2_mseq100.set",
      "source_set_sha256": "8206734d11650778e8d5a22ef385dc0d890c85c64b70d7867ff8918cbbde3bd7",
      "source_fdt_sha256": "e9f9e321ba7303a5f96934d690a4521dba0e9b6d36be8fccc94d44019fde74c2",
      "official_labels": [
        1,
        2,
        4,
        3,
        4,
        2,
        3,
        1,
        1,
        2,
        3,
        4,
        2,
        1,
        4,
        3,
        3,
        2,
        1,
        4,
        4,
        1,
        3,
        2,
        3,
        4,
        2,
        1,
        4,
        2,
        3,
        1,
        2,
        4,
        1,
        3,
        1,
        4,
        3,
        2,
        3,
        1,
        4,
        2,
        2,
        4,
        1,
        3,
        4,
        3,
        1,
        2,
        2,
        4,
        1,
        3,
        2,
        1,
        4,
        3
      ],
      "min_trial_gap_seconds": 3.416
    },
    {
      "subject": 3,
      "file": "data/processed/s03.npz",
      "sha256": "6326d1161242e21c46855001129e0c08f8c8dd4f3fe4355dc685fd6d33516f58",
      "shape": [
        60,
        8,
        1100
      ],
      "source_set": "4Class-CVEP/P3/P3_mseq100.set",
      "source_set_sha256": "570c55aebd6387e3a9b8f4191f5c5a595bcf7a3f605bef20eca32c2af372e047",
      "source_fdt_sha256": "4625c626db1966efb36e9a9b6e5f4b02cb865542557c2f41e6fe6376e6d74c3f",
      "official_labels": [
        3,
        1,
        2,
        4,
        1,
        2,
        4,
        3,
        4,
        2,
        3,
        1,
        3,
        2,
        4,
        1,
        3,
        4,
        1,
        2,
        1,
        3,
        2,
        4,
        2,
        1,
        3,
        4,
        1,
        3,
        4,
        2,
        2,
        4,
        1,
        3,
        1,
        2,
        3,
        4,
        3,
        2,
        4,
        1,
        4,
        1,
        3,
        2,
        3,
        4,
        1,
        2,
        4,
        1,
        2,
        3,
        1,
        2,
        4,
        3
      ],
      "min_trial_gap_seconds": 3.416
    },
    {
      "subject": 4,
      "file": "data/processed/s04.npz",
      "sha256": "db584c2cf330102b061c0fa820571329f810bf3aa8f0bbad429f76f07f97b963",
      "shape": [
        60,
        8,
        1100
      ],
      "source_set": "4Class-CVEP/P4/P4_mseq100.set",
      "source_set_sha256": "19b310af5756a8eb7d047fd3952aa66e7a196035ca46a108a2db98228a6b182a",
      "source_fdt_sha256": "141c491190294fbb39c7f0d13f21c0f9faaca2988763b4d8b19014b2ffb38c94",
      "official_labels": [
        3,
        1,
        2,
        4,
        1,
        4,
        2,
        3,
        1,
        2,
        3,
        4,
        3,
        1,
        2,
        4,
        4,
        3,
        2,
        1,
        1,
        2,
        3,
        4,
        3,
        4,
        1,
        2,
        2,
        3,
        4,
        1,
        2,
        3,
        1,
        4,
        2,
        4,
        1,
        3,
        2,
        1,
        3,
        4,
        4,
        3,
        1,
        2,
        4,
        2,
        1,
        3,
        3,
        2,
        1,
        4,
        1,
        4,
        3,
        2
      ],
      "min_trial_gap_seconds": 3.416
    },
    {
      "subject": 5,
      "file": "data/processed/s05.npz",
      "sha256": "0901c8dd397b1789444c80b6070cf5278190f34c595b502daf70bea80239765d",
      "shape": [
        60,
        8,
        1100
      ],
      "source_set": "4Class-CVEP/P5/P5_mseq100.set",
      "source_set_sha256": "971dbc3f2675028f9dc12614f8a3375a73ddad8aae917faa3962a53066d6bbd3",
      "source_fdt_sha256": "e1d122778699a048ec7610d73c7cac0af5f073a421223e31dda303b8716830dd",
      "official_labels": [
        3,
        2,
        1,
        4,
        2,
        3,
        1,
        4,
        4,
        2,
        1,
        3,
        1,
        3,
        2,
        4,
        1,
        2,
        4,
        3,
        2,
        4,
        1,
        3,
        3,
        2,
        1,
        4,
        4,
        3,
        2,
        1,
        3,
        2,
        4,
        1,
        4,
        1,
        2,
        3,
        2,
        3,
        4,
        1,
        3,
        4,
        1,
        2,
        1,
        2,
        4,
        3,
        4,
        3,
        2,
        1,
        1,
        2,
        3,
        4
      ],
      "min_trial_gap_seconds": 3.416
    },
    {
      "subject": 6,
      "file": "data/processed/s06.npz",
      "sha256": "f691533e246f0ef94a37912ead070dd52744afc8e18c0a8abb9b394263eb4684",
      "shape": [
        60,
        8,
        1100
      ],
      "source_set": "4Class-CVEP/P6/P6_mseq100.set",
      "source_set_sha256": "c7ff6e1ec2763642d7cb8ffb68bc9bbb10934f366964d549ecf4091b45a1b96e",
      "source_fdt_sha256": "d98426ddb9811c8674842f94f466d51bcc683c9407c6a5844efae845acd51edd",
      "official_labels": [
        3,
        1,
        4,
        2,
        3,
        4,
        2,
        1,
        4,
        3,
        1,
        2,
        4,
        3,
        1,
        2,
        2,
        4,
        3,
        1,
        3,
        1,
        2,
        4,
        2,
        3,
        1,
        4,
        4,
        3,
        1,
        2,
        2,
        1,
        4,
        3,
        4,
        3,
        2,
        1,
        2,
        1,
        4,
        3,
        4,
        1,
        2,
        3,
        4,
        2,
        3,
        1,
        3,
        2,
        1,
        4,
        3,
        2,
        4,
        1
      ],
      "min_trial_gap_seconds": 3.416
    },
    {
      "subject": 7,
      "file": "data/processed/s07.npz",
      "sha256": "be69928c9d9ef51f51000f7b1ceef5100afc53fbbb0fbbf2e3020576bc858e93",
      "shape": [
        60,
        8,
        1100
      ],
      "source_set": "4Class-CVEP/P7/P7_mseq100.set",
      "source_set_sha256": "09b509c1778c5a9577b3fcb9098961e4a651bd50e943bbae86b9a76577fa6c9f",
      "source_fdt_sha256": "275ace677f0035bcf633322f27485a4d6518b9cba0e04db6919041f37bf0c858",
      "official_labels": [
        1,
        3,
        4,
        2,
        2,
        3,
        4,
        1,
        3,
        2,
        4,
        1,
        2,
        4,
        3,
        1,
        1,
        2,
        3,
        4,
        4,
        3,
        2,
        1,
        4,
        3,
        1,
        2,
        1,
        4,
        3,
        2,
        1,
        3,
        4,
        2,
        1,
        3,
        4,
        2,
        4,
        2,
        3,
        1,
        3,
        2,
        1,
        4,
        3,
        4,
        2,
        1,
        2,
        1,
        4,
        3,
        1,
        2,
        4,
        3
      ],
      "min_trial_gap_seconds": 3.416
    },
    {
      "subject": 8,
      "file": "data/processed/s08.npz",
      "sha256": "7e64600f676de506be63ca02a62fa4d3960e027037bd67eab42d64419fd44486",
      "shape": [
        60,
        8,
        1100
      ],
      "source_set": "4Class-CVEP/P8/P8_mseq100.set",
      "source_set_sha256": "15e5cf3960858c73fa056d2b6670351f57517d820bf074944d46ddd7d15839f2",
      "source_fdt_sha256": "f81de07d65c2a311a743e187713fdff14114fb5904ab053c90f14fd6aa7da2a8",
      "official_labels": [
        1,
        3,
        4,
        2,
        2,
        4,
        3,
        1,
        4,
        1,
        2,
        3,
        1,
        2,
        3,
        4,
        2,
        3,
        1,
        4,
        1,
        4,
        3,
        2,
        2,
        3,
        1,
        4,
        3,
        2,
        4,
        1,
        4,
        1,
        2,
        3,
        4,
        1,
        2,
        3,
        2,
        1,
        3,
        4,
        3,
        1,
        4,
        2,
        3,
        1,
        4,
        2,
        2,
        4,
        1,
        3,
        2,
        4,
        3,
        1
      ],
      "min_trial_gap_seconds": 3.416
    },
    {
      "subject": 9,
      "file": "data/processed/s09.npz",
      "sha256": "2517d7cb79a6b7b2f958e9a66bb4ea0eb11f6680f4c4dd309a0a07929df8e825",
      "shape": [
        60,
        8,
        1100
      ],
      "source_set": "4Class-CVEP/P9/P9_mseq100.set",
      "source_set_sha256": "3c5b1583aa82400190ad9e6d2e34507ef4a8a288453e4a100c801409f2a86e22",
      "source_fdt_sha256": "ac65caee10c20bc47738d81677fc1f9308d32e66714bd9e9cdc72a0375328652",
      "official_labels": [
        3,
        1,
        2,
        4,
        2,
        3,
        4,
        1,
        3,
        1,
        2,
        4,
        2,
        1,
        4,
        3,
        4,
        2,
        1,
        3,
        4,
        3,
        1,
        2,
        3,
        4,
        2,
        1,
        4,
        1,
        3,
        2,
        2,
        1,
        3,
        4,
        4,
        1,
        2,
        3,
        4,
        3,
        1,
        2,
        2,
        3,
        1,
        4,
        4,
        3,
        1,
        2,
        1,
        2,
        4,
        3,
        1,
        4,
        3,
        2
      ],
      "min_trial_gap_seconds": 3.416
    },
    {
      "subject": 10,
      "file": "data/processed/s10.npz",
      "sha256": "c93b9004b501cbe03d36de086326c24e6356ee6e242151419d1e1b09c066ca21",
      "shape": [
        60,
        8,
        1100
      ],
      "source_set": "4Class-CVEP/P10/P10_mseq100.set",
      "source_set_sha256": "396133c8a9540bcc13667c9fc0d5aa00a78e522ec6b61e857c04d435d1e507cd",
      "source_fdt_sha256": "59ea8c1735bc0e1624185370514baa0c667cd410bb3c3da389d78168464bce8f",
      "official_labels": [
        3,
        4,
        2,
        1,
        4,
        3,
        2,
        1,
        4,
        3,
        2,
        1,
        2,
        1,
        3,
        4,
        4,
        3,
        1,
        2,
        2,
        4,
        1,
        3,
        2,
        1,
        4,
        3,
        2,
        4,
        1,
        3,
        1,
        3,
        4,
        2,
        2,
        4,
        1,
        3,
        1,
        4,
        2,
        3,
        3,
        4,
        1,
        2,
        3,
        4,
        2,
        1,
        3,
        1,
        2,
        4,
        4,
        1,
        2,
        3
      ],
      "min_trial_gap_seconds": 3.416
    },
    {
      "subject": 11,
      "file": "data/processed/s11.npz",
      "sha256": "ed264cf4b030aa1abcacbb4c070b204106215edcb933750d494822dc5d6660ce",
      "shape": [
        60,
        8,
        1100
      ],
      "source_set": "4Class-CVEP/P11/P11_mseq100.set",
      "source_set_sha256": "c7f9031ab3649a635f498d9bcad6d55491be55e13941a29f2f2e0a5d84be7c12",
      "source_fdt_sha256": "06b1571e481d59edd65ed8510b0b1653b824c8a270f30999614d09aed775405f",
      "official_labels": [
        1,
        4,
        3,
        2,
        2,
        3,
        4,
        1,
        1,
        3,
        2,
        4,
        1,
        2,
        3,
        4,
        4,
        2,
        3,
        1,
        2,
        3,
        4,
        1,
        3,
        4,
        1,
        2,
        2,
        3,
        1,
        4,
        1,
        4,
        3,
        2,
        3,
        2,
        4,
        1,
        1,
        3,
        2,
        4,
        3,
        4,
        2,
        1,
        2,
        3,
        4,
        1,
        1,
        3,
        4,
        2,
        1,
        2,
        4,
        3
      ],
      "min_trial_gap_seconds": 3.416
    },
    {
      "subject": 12,
      "file": "data/processed/s12.npz",
      "sha256": "29df0a456fa5c1c742238f0e82b5f34165781a1bcbc3cd15aa63f7b21faf281f",
      "shape": [
        60,
        8,
        1100
      ],
      "source_set": "4Class-CVEP/P12/P12_mseq100.set",
      "source_set_sha256": "c78c182916c8e7440d5169aefdc8917c14b714fab36ef504b05e25b58529006e",
      "source_fdt_sha256": "9826b6b5f388dd0366300debee42f9fe830632d5f13e932265b640dcc2d7c073",
      "official_labels": [
        3,
        1,
        2,
        4,
        1,
        2,
        4,
        3,
        1,
        2,
        4,
        3,
        2,
        4,
        3,
        1,
        2,
        3,
        1,
        4,
        1,
        4,
        2,
        3,
        3,
        2,
        1,
        4,
        1,
        2,
        3,
        4,
        4,
        2,
        3,
        1,
        4,
        2,
        3,
        1,
        4,
        2,
        3,
        1,
        2,
        4,
        3,
        1,
        4,
        2,
        1,
        3,
        3,
        2,
        4,
        1,
        3,
        1,
        4,
        2
      ],
      "min_trial_gap_seconds": 3.416
    }
  ],
  "classes": 4,
  "sfreq": 500,
  "window_samples": 1100,
  "window_seconds": 2.2,
  "band_hz": [
    1,
    60
  ],
  "channels": [
    "O1",
    "O2",
    "Oz",
    "Pz",
    "P3",
    "P4",
    "P8",
    "P7"
  ],
  "original_channels": 32,
  "code_frames_used": 132,
  "official_code_frames": 132,
  "fps": 60,
  "label_rule": "original annotation suffix 1..4 -> 0..3; not code-order-derived",
  "code_mapping_audit": "all 720 original annotations match the fixed official-target codebook",
  "codes_sha256": "b3aa0589e486409b5f4930dc3d4086fae474cdfc12b1162ca4d95dfe8e1702e4",
  "full_codes_sha256": "b3aa0589e486409b5f4930dc3d4086fae474cdfc12b1162ca4d95dfe8e1702e4",
  "protocol_sha256": "509b2096d8bff1155c38c32775e23282e2d76b8efbfb24f34f2fb83d527d2716",
  "preparation_sha256": "4694fd80cd3428ac29a6f0cde816eee529c61366136843bbb6b9995d19bbae97",
  "archive_md5": "51aafc3d0a0a7e91244e2743043c5950",
  "mne_version": "1.12.1"
}"""

ARRAY_REFERENCE = r"""{
  "format": "acra_array_reference_v1",
  "array_hash": "SHA256 of exact contiguous C-order bytes; dtype and shape separately bound",
  "datasets": {
    "thielen": {
      "historical_manifest_sha256": "401bb3fce889365d82b6bd4b877e22ced1b4a949521c5e5ce3b96afdbdb72468",
      "design_sha256": "ac64f7ad0613e46f91c9ef13e9c128ed1b44ae553406cc0da62283ba9d6a13f2",
      "subjects": [
        {
          "subject": 1,
          "file": "sub-01.npz",
          "historical_file_sha256": "3ef6aec0c3a0a588fe067eee56776f45eda58bcb6f39397361e7ad000e97d6af",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "b36b8c8dccb1ff5dd2877af1f20913ff910dfadccec89308859960ef1fb6897c"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "807f4282681c98a458185d4042172241b310180c6494d5c6ac1f71083b7c5053"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "36833e8bb32b89aab4a93169958568c7b73912ec46a2e64c7f67acd9fa5381bb"
            }
          }
        },
        {
          "subject": 2,
          "file": "sub-02.npz",
          "historical_file_sha256": "b8bc76a122f98c9558e9bbf8cd5f8b9569d94e5e5e1fb926d17dc3e79fb4c9d0",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "8fd38a591efdf960b83d8fec33a5352a5ca142f98097874ad67b9a8e1cf8e410"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "c0b040ef2cb8037ca75b762bebb2a37779d3b1dea073906659175454c8ddc709"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "cfe89ea2a8208aec2bc0708ccae285727e042da14542020b82f2539970f9fb0f"
            }
          }
        },
        {
          "subject": 3,
          "file": "sub-03.npz",
          "historical_file_sha256": "a13b48613ddac57e939a30d4e811da50ca9ab29d0b387c44b1fb5caa6f3af9c7",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "9c206c02427a15767c800b4cdadfc25a4d617e19806e4e2a910e5523a4e7564b"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "ec7126f56c4dbcac2adf9427ecbeec4f3ab2ddd1110b3dac9875c9f24f7980e0"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "614da98e8d0799729fea8c1fcf6debc6b0cd3455441ca692ac77a2c5087f3678"
            }
          }
        },
        {
          "subject": 4,
          "file": "sub-04.npz",
          "historical_file_sha256": "77624403ea411ce234b38ea5aeba2a5bb5f97821321dec3e78e00a9e45aacab7",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "b582a11d50a76d515f781d73ac64533f7644906516badb6d7067d678a74711ee"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "a363af510bdadcfc8bfd8bd8ea9e0cb49c35ef44c1da84ce695d686e6a1a1a1c"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "60e9ff7be57c4ecd6da1448305f4617f728236280f409a582a42e50ad5a94cf5"
            }
          }
        },
        {
          "subject": 5,
          "file": "sub-05.npz",
          "historical_file_sha256": "d32c2af923f9a61257e8b30534a9844a97f52558f3478437cb7da5f01a890a65",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "0d6b4ed544591d989e170b8a9aaaa348729fff2f117f2489a958cb0f1cb74beb"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "2dcb849a0e2e9efa6732effd5598e92eb8784515711741326910c1eca386d374"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "60e9ff7be57c4ecd6da1448305f4617f728236280f409a582a42e50ad5a94cf5"
            }
          }
        },
        {
          "subject": 6,
          "file": "sub-06.npz",
          "historical_file_sha256": "19dc5e1ef9dfe1a332d13690e88a43f1d3a180e9b91bd7be05b11dedf98080de",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "86838b68faf3bda78033ac7e93ea50792f92967baa39ee5ff305646553b86934"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "38af3ed5a88532bab0a869f52a9d1b383e465a4006f900ff1597c5b1ec41bb43"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "60e9ff7be57c4ecd6da1448305f4617f728236280f409a582a42e50ad5a94cf5"
            }
          }
        },
        {
          "subject": 7,
          "file": "sub-07.npz",
          "historical_file_sha256": "42632fb82454dfc988b82159a57cc15c7319965a6baf954840e4ff29ccf99922",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "9143a070762dcc679a0501192b28333da808b8b9a80e7749664b52344caa57a5"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "d24de2286190286705f7c693169ac4d6daa1ae70cca37108d156f7889e25253e"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "614da98e8d0799729fea8c1fcf6debc6b0cd3455441ca692ac77a2c5087f3678"
            }
          }
        },
        {
          "subject": 8,
          "file": "sub-08.npz",
          "historical_file_sha256": "7da95e772854e803fcd9688510d369e578617ae586fc59ecded33b79499b0d5f",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "a5fdbbaf654b0594dbb9df029625a81ebd8b2351837581a0af260a3214d6104b"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "68f2c7830ee7d9dedcef3a2c2d46f7f2fd0be7f733d8ac2350577e1041499089"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "e445cc8b1b46dc175bc7b1e1d6ab54cd2e6724a4a19fdd0027876ad28e9d21f2"
            }
          }
        },
        {
          "subject": 9,
          "file": "sub-09.npz",
          "historical_file_sha256": "0d84d09058e9070fc5427d0db29f2755ea6223737df399329caca1984f04faa0",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "501993835fd67e48478048a21a723ba0eff7e02c0bd3d9b215f15c0a3506b391"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "1b432f8790908554c1a99fc8d9fa8af5063c805277cdaa0e1724c75cc1d1fa41"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "60e9ff7be57c4ecd6da1448305f4617f728236280f409a582a42e50ad5a94cf5"
            }
          }
        },
        {
          "subject": 10,
          "file": "sub-10.npz",
          "historical_file_sha256": "6d1c2662f725e12e06f75219dd35980794312c600ed8bda72424eb015cbe63f7",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "37c48e4eafc8920a23637495241bc305a0e07074e2b47a8524617ba1a68c3219"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "fb98889949daf8f18ad3089ff161bc23edd2235738edd6a9ea095c161397f79d"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "614da98e8d0799729fea8c1fcf6debc6b0cd3455441ca692ac77a2c5087f3678"
            }
          }
        },
        {
          "subject": 11,
          "file": "sub-11.npz",
          "historical_file_sha256": "ce0c37f5342ce9515da163242490973e3e8d28aa7910875e23712fc7b54436a5",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "c0b26766a7c7535309993999676efd0587b92e188cec05d8e5ec44ec9889eb78"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "56260d81dcbebaf3213ed8e0977ad7b952182ec43b7de318def61e3c5f97feba"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "60e9ff7be57c4ecd6da1448305f4617f728236280f409a582a42e50ad5a94cf5"
            }
          }
        },
        {
          "subject": 12,
          "file": "sub-12.npz",
          "historical_file_sha256": "7b23bd32a9f9d46cfaf180e4bae495ad5d10d9f480d6e5840da2a0cf58e22294",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "af0ff6df8889941b458d5441d08f39ff1f68b5c7c64149bed935b94d5aa16b89"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "862f8274341a4b4b764d0f4982b97744d5a44476fff6516c6a928771447570d6"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "60e9ff7be57c4ecd6da1448305f4617f728236280f409a582a42e50ad5a94cf5"
            }
          }
        },
        {
          "subject": 13,
          "file": "sub-13.npz",
          "historical_file_sha256": "277df47b0fefc5eb0b7e8c10082649620950c8a10e1c9bf4323f4db49fabf4c2",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "ed6dac9678b4e8e7c4ee87c9488ba49e98d18cbf52beb788b09944af24ebfd45"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "7cad3d7b93086fae5fbb52e8945a4e547e6d567fd495cc4a6e1d2ce89339ef44"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "60e9ff7be57c4ecd6da1448305f4617f728236280f409a582a42e50ad5a94cf5"
            }
          }
        },
        {
          "subject": 14,
          "file": "sub-14.npz",
          "historical_file_sha256": "9e6b43685199256a0c19e1306879cce5c9c0d20b4c31414c9117471cf70eedf1",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "4f9cd16a39874aeb9851d0c3ca8e2bca6bdf09f03c7232c24c0ab775f499cc81"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "a02c2bdb44abca9ab57c3633566094df502f65fb692bcc57804dd1b32c0fc977"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "6da9797e6125e03806bf35bd1fa96a7d47ab58ea089a4840d966876f8da86e6e"
            }
          }
        },
        {
          "subject": 15,
          "file": "sub-15.npz",
          "historical_file_sha256": "c0e640525c1012a88666e6f5b85472220bef5abd86c57deae5c15c5fe5f46259",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "af617ba73b0bf9edb2827317537edf9ff3db6036654dcc6c967d9bfc03b722cd"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "77a6a9f91f90962452f11edf288181f373714d7aaeea675b47751f600b7b950d"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "3f3c073862d1beab742fc56b9b85b8da99c45c1f241affb4bd424d93c25a64c7"
            }
          }
        },
        {
          "subject": 16,
          "file": "sub-16.npz",
          "historical_file_sha256": "a9baaf9ce5d967652f4c0a23b78ee37dbe189607a45f359b93971d8dd83a0d04",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "6b8a02381761d9c23ec927abe07ef582c7731e2300ba6a1ddd46abe06fab2887"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "5df656f866f9598cf3299e37545810f44f6d10ad2a6d8d30ffc44b2724b54059"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "60e9ff7be57c4ecd6da1448305f4617f728236280f409a582a42e50ad5a94cf5"
            }
          }
        },
        {
          "subject": 17,
          "file": "sub-17.npz",
          "historical_file_sha256": "bc50d90859ca2e39d68132fc9883d65da4a46c90065b7108d3f553ec57219b78",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "97cf61b6265267e3417cad1e7fee9d2cf2b7ce3812be451c4a4826463ad6df3c"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "6b62f41a88f8f56b73595d5a565b12c1219c4886cd97afc18e2f674eb4544028"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "6da9797e6125e03806bf35bd1fa96a7d47ab58ea089a4840d966876f8da86e6e"
            }
          }
        },
        {
          "subject": 18,
          "file": "sub-18.npz",
          "historical_file_sha256": "2e76c8d00bbd0187f2110e0e50e18e8c26d6ff2d70772325b1d1d68f8aad365a",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "30f35d688f4e6d9c12d34261c28b9b9d87d0def42db6f27983c0a76b7f113401"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "60ea5af064289875384ce291a2d593295c217f5a0c12ec4e3c5b76ef0862d74b"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "614da98e8d0799729fea8c1fcf6debc6b0cd3455441ca692ac77a2c5087f3678"
            }
          }
        },
        {
          "subject": 19,
          "file": "sub-19.npz",
          "historical_file_sha256": "3a4e41182e55cca49c991f53ac850e1f7c261cf020447b64220921ff62b4cf6c",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "1c096f537d51491486117f70c04a598a3d6c05b87282830a7c10624392b167bd"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "27cac1d2146f761db0b6d24a023c2661b98d3c77f23cae4250281825db85b930"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "60e9ff7be57c4ecd6da1448305f4617f728236280f409a582a42e50ad5a94cf5"
            }
          }
        },
        {
          "subject": 20,
          "file": "sub-20.npz",
          "historical_file_sha256": "6556f97e2c9d9bbf5e2f3867e8e613756f1999b458bcba5491b78e5215c718b3",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "19b82a9ff156a9da5c63a55c0b34a55d3a4ae9ea83adf7f8f0f5ca2d3956943b"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "bfc37d29aed09b019cea223e761938f836f5dcfcc2397f80694729357314a59b"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "b3fbe8c6a9bac59492ccf8d9877544c3c5864ced7bf1fd9056ce561cfc001e52"
            }
          }
        },
        {
          "subject": 21,
          "file": "sub-21.npz",
          "historical_file_sha256": "1bcbf2a5667333d5ea2effddb47cb978b59fff309507c8a8e5e81bf58fd890cc",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "c31bd0811d9437d3c98a9c3048e75516bb1c739e2e2eb2c63b34fa457c3b04e0"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "17d5a6d4c0c8e9f530ba9ce32c72743fb5ba85edf39c3408e940c202ba02d23a"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "6da9797e6125e03806bf35bd1fa96a7d47ab58ea089a4840d966876f8da86e6e"
            }
          }
        },
        {
          "subject": 22,
          "file": "sub-22.npz",
          "historical_file_sha256": "b083559e921c3655f33979216a19603f6dc16fa67e65a735da0ec183008bf7af",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "76bdb1b5832ba761375bae38248b4710b5afb48585ddf2875208571af6279a88"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "6ab1f75b11217b58d65351da0c9c783a477ef6e307abe436372f10b8006cc1b0"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "2cebc3466d422f6da0c14db36b48727d4dc4b9157ec08bb7b4abb1eb3e5035da"
            }
          }
        },
        {
          "subject": 23,
          "file": "sub-23.npz",
          "historical_file_sha256": "aa08bd84da43ecd86ede1c5c2efb034f0cd227e7d18c9b39bf1c7c28b6214ee7",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "b9fd4ffa8fd282deadda439a05983231bef16ef7b3c49835f746268d75a4bc64"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "d4cc2fdaece925329938946ba8d6e54a5083198775572cc6a462e768fcb91739"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "6da9797e6125e03806bf35bd1fa96a7d47ab58ea089a4840d966876f8da86e6e"
            }
          }
        },
        {
          "subject": 24,
          "file": "sub-24.npz",
          "historical_file_sha256": "ba803c918519b5fd7ba4c56c0988ea9d97ea600525d98ce0c1c81ccaad246bf2",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "2f541d8a0c0aa0945f7133f5ee7a6130a427189c64334c28e4c94a7dbcd17461"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "f4057e697dbfaa3c506d03cceee1bd1f0294066356fa44612ce1dcc8e41ac125"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "60e9ff7be57c4ecd6da1448305f4617f728236280f409a582a42e50ad5a94cf5"
            }
          }
        },
        {
          "subject": 25,
          "file": "sub-25.npz",
          "historical_file_sha256": "c7f871c9f3ff3a3aeed0eb1a99c7d1345f8f9cb56b2f4558c251958cfa1ad5d6",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "8da8619c50452020b20fa1ab55514dec985347647de9b5e0b3e0ccabce3791b1"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "f1639cf6552643048844fe92d13cd2cc96614e52844e3426d631ceb2d0f0184d"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "b3fbe8c6a9bac59492ccf8d9877544c3c5864ced7bf1fd9056ce561cfc001e52"
            }
          }
        },
        {
          "subject": 26,
          "file": "sub-26.npz",
          "historical_file_sha256": "f709e8f8d1f6d9fbcd7b4ed3a68fbdc469fe45d37d4c34b434bb970b91dd3c4d",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "b771624ff6f9636c8649dd266e9d63a4b31cf2c016c6f230bc9d11e088ad967d"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "45ebe7cc7e06065dcffe0acf5ad61d2d7c2719428a0e75e5afc2dee92766b66d"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "324844086ace3574f938f589188b921539a89fb525bac6ffc3f75602fab8059d"
            }
          }
        },
        {
          "subject": 27,
          "file": "sub-27.npz",
          "historical_file_sha256": "6657b1b2a4cd45222e275b8b15e35215b25dbe566e9e40c8ea047ec2feedbf3d",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "64f92c30a4bcf0d357e4e900743e42c5e64a25b8a7e95ce64c8e4bef2af8b282"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "6efb1164bc9e89685f2cbf907208fcfa396b95f614b3377cc5c542f65c38a0d7"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "f8a56766281e9d8af59aab4a8b1650778e53f4f80325120474673ce4f38b2b38"
            }
          }
        },
        {
          "subject": 28,
          "file": "sub-28.npz",
          "historical_file_sha256": "5f1752de9f3c6227bd67e86598c39b0e47f8b3e06cba9bf313326f6d1ffd973d",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "189c9617924eb43197336bbe480c74c26fae39a54940eb414815f733d639cd65"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "c49c09a0b683575b23064f734bffb7069d6baaf67bc51106730ea9b1c447f6de"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "614da98e8d0799729fea8c1fcf6debc6b0cd3455441ca692ac77a2c5087f3678"
            }
          }
        },
        {
          "subject": 29,
          "file": "sub-29.npz",
          "historical_file_sha256": "a947073796f78a65ce141361b20ff22eb7a247b293036b81ce687eaa223ff2fe",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "9987c85a0b632eb3a1d0e86004a8c2eaaaac97d16d72d26867885bfb97f5f801"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "9f392d10b114aac9aef709b90bb01b14de94c178cd07cc768059a714dfdfda70"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "4d44387d0b51182e9be708c14995470773db1f5612bed964ee73a813a3f58f50"
            }
          }
        },
        {
          "subject": 30,
          "file": "sub-30.npz",
          "historical_file_sha256": "f523d02577262262844844f95d1fd470d2b4d255c3db4779f8174cf02731fda9",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                100,
                8,
                2150
              ],
              "sha256": "164e46306a470580a29fa92f6997a725a21fa690af7c9d721a6d917194f4e8f9"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "670c085a08baaafddcf0ebaa14818797e8cd9cd3ba0aa244bba4a19da5a6cc01"
            },
            "trial_ids": {
              "dtype": "<U10",
              "shape": [
                100
              ],
              "sha256": "0a7fd0b371a24a603d0cdadd72bc9c5fa5c3c2d10e2f7574067aeabe2491210e"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                100
              ],
              "sha256": "b3fbe8c6a9bac59492ccf8d9877544c3c5864ced7bf1fd9056ce561cfc001e52"
            }
          }
        }
      ]
    },
    "cv100": {
      "historical_manifest_sha256": "1fdd39e56422e5d899805a93059a3afc008fd8ba2ccfd5ed5a0e844c78cdeed2",
      "design_sha256": "2e2596ee08756937815c9adbabcf436615e3b4e2a06595b180136da8c3be104c",
      "subjects": [
        {
          "subject": 1,
          "file": "s01.npz",
          "historical_file_sha256": "02a097df99c8a62da9cfc69eff1d4d8915f428acc364f97deddce480527fc9db",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                60,
                8,
                1100
              ],
              "sha256": "cd4a0b5a077c470da8b108a4a24fda8b76c8f7f8b3d75f0172ca8a8336a09bbe"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "97884659d6e194d197666ed189a401cfaf2664d04c9d7382c853942b7cd89915"
            },
            "onsets": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "6b6dc4337ff9757c4f02fabb1dc9d50872d6ebea951fa1d99be44d767bfc8289"
            },
            "trial_ids": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "ee38cecf7869d6f01677c5236f8c56a9aaaf8ae9098b73776c4ae0db103bcfed"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "569b521c940660020d6fc4898ef55c512ff27d2d1b08c594ba28733669f691c7"
            }
          }
        },
        {
          "subject": 2,
          "file": "s02.npz",
          "historical_file_sha256": "ef79ec65381f1a1bf6b798cf9d2b5f29679cd5b7624fae1f66393e7480926a24",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                60,
                8,
                1100
              ],
              "sha256": "1d02f32d87613d5e159e6317f8f149949c94a90779d62d23b5770880a3c32a3b"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "97884659d6e194d197666ed189a401cfaf2664d04c9d7382c853942b7cd89915"
            },
            "onsets": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "481ae2a8d4d77b7fc2d574d1d681adbe4401c3e6e4049f22fd3587b8d94f581b"
            },
            "trial_ids": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "d7418b46b60c20205e4548ad05b38e2f52686de417f15c23f4a3c4216fa522a3"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "3ebea23ab26e757d07e99cc08035fe5e0afd18479328bdab3b53efa06d10f2e3"
            }
          }
        },
        {
          "subject": 3,
          "file": "s03.npz",
          "historical_file_sha256": "6326d1161242e21c46855001129e0c08f8c8dd4f3fe4355dc685fd6d33516f58",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                60,
                8,
                1100
              ],
              "sha256": "637eed430620b6275ccfa64466dc93bb8866c83058f08fb01c4d4bf1c3c00e78"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "97884659d6e194d197666ed189a401cfaf2664d04c9d7382c853942b7cd89915"
            },
            "onsets": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "634dde48ba6d1507c0cde53326a8718b10abc18adc41b7dec3cddee3a5278d9f"
            },
            "trial_ids": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "bf9598393e8f0d06e62397c7c6511699ad337d9b383bbf9102dcfdaa348b04e0"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "b7795b3fe72b85b289e73638d7524de6fc573c695315c686612ba3b673868d55"
            }
          }
        },
        {
          "subject": 4,
          "file": "s04.npz",
          "historical_file_sha256": "db584c2cf330102b061c0fa820571329f810bf3aa8f0bbad429f76f07f97b963",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                60,
                8,
                1100
              ],
              "sha256": "5af5a42c3bcf02c18ec864e3031dc3a37fd97cbf49bc605a88b1f0fbbb3ee07f"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "97884659d6e194d197666ed189a401cfaf2664d04c9d7382c853942b7cd89915"
            },
            "onsets": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "621aa6b17df8a6bdcdc6a4aba77cc942bcf4a238fc47f33bc316ee672f5b7a70"
            },
            "trial_ids": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "ad34dad2094c1bc4930963c39ca5c316ff20a5d2ecf32e562bce980b2ff30008"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "d4573e982f04c4418e55ce428ae5b59b84b26ef23fc5ba148e679103ebf3b450"
            }
          }
        },
        {
          "subject": 5,
          "file": "s05.npz",
          "historical_file_sha256": "0901c8dd397b1789444c80b6070cf5278190f34c595b502daf70bea80239765d",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                60,
                8,
                1100
              ],
              "sha256": "a9ade182bbfe6ff43f9c8a7f170ba8495b7ea2df9485fc54e447ada9a2ee43a0"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "97884659d6e194d197666ed189a401cfaf2664d04c9d7382c853942b7cd89915"
            },
            "onsets": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "eafebdd4bffd02a833d3ce17cd1f3f5c0394dd3456ba3b574dbeb52d76271ef4"
            },
            "trial_ids": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "f94f4a9718c8ef029071681fe5acb393fbcd53ac3e52ba93f08310bea63e822a"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "0f548584c82f2e1707b999b82f83e2f83801bf3c48ba7de7de209008e4b43a60"
            }
          }
        },
        {
          "subject": 6,
          "file": "s06.npz",
          "historical_file_sha256": "f691533e246f0ef94a37912ead070dd52744afc8e18c0a8abb9b394263eb4684",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                60,
                8,
                1100
              ],
              "sha256": "90919e279e728dc6dd550a4c91239713596500293d261287cd3e11c1b169158d"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "97884659d6e194d197666ed189a401cfaf2664d04c9d7382c853942b7cd89915"
            },
            "onsets": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "226144fe57ee2c666f74b89ca8c25a1034772b4e1db650f7bfd6c346dfe5de04"
            },
            "trial_ids": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "b7a828b66bf87d2dafd6f2920badd918ba3a249f0884f4ba0bfe1685d83a0a36"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "6cf6cfda9de028528463b2db4ef7b06d08a49eb5aeca35ed1c7e8af455e6cd7a"
            }
          }
        },
        {
          "subject": 7,
          "file": "s07.npz",
          "historical_file_sha256": "be69928c9d9ef51f51000f7b1ceef5100afc53fbbb0fbbf2e3020576bc858e93",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                60,
                8,
                1100
              ],
              "sha256": "777567fff836102a6bb8a3987f897ebe13758955f02959c1b1a914ef5e0ba9fb"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "97884659d6e194d197666ed189a401cfaf2664d04c9d7382c853942b7cd89915"
            },
            "onsets": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "f5b86c2a12348ae464eec00bbdd24368f1414539eadbf8b03ed6da1ed0a29c6a"
            },
            "trial_ids": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "fc2cc22ba08a9d7730d436a7cf46973cd0f4694f95b17d8bbfc8c5932f5e7135"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "67d9ef6d7d82f931dd234c880fdeb5fe431560728cc424d30d25c1ddbac96bd2"
            }
          }
        },
        {
          "subject": 8,
          "file": "s08.npz",
          "historical_file_sha256": "7e64600f676de506be63ca02a62fa4d3960e027037bd67eab42d64419fd44486",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                60,
                8,
                1100
              ],
              "sha256": "a033de72f477fe4c4965b5de59257e8e75fafeceb90b7af270be987905ea89bb"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "97884659d6e194d197666ed189a401cfaf2664d04c9d7382c853942b7cd89915"
            },
            "onsets": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "b0e61123fa62f2337952482682afebb9b2e03dff3e84054ed8100f2e852858d1"
            },
            "trial_ids": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "0d7ad07e16ecc294a3450d40e6f72f400f8c061c73b9c99f4222b969b326107c"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "306352e57f79182d5f65dde435d4e9af28fc63201bcc82786fb62784893f468c"
            }
          }
        },
        {
          "subject": 9,
          "file": "s09.npz",
          "historical_file_sha256": "2517d7cb79a6b7b2f958e9a66bb4ea0eb11f6680f4c4dd309a0a07929df8e825",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                60,
                8,
                1100
              ],
              "sha256": "fe08018bb6ce212e8f2b8ecb81e6df425b1437ef57c0deb3ae9d65bc390f9d90"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "97884659d6e194d197666ed189a401cfaf2664d04c9d7382c853942b7cd89915"
            },
            "onsets": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "6c7c64482dd5d26bbd769a8a21063bf2b1b232d7b5acf9c78fc9cb3a6b1b3df8"
            },
            "trial_ids": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "80eaf5131401b648588b87d1539fbeb1f780fb71c798cd9c0842ce5b4aedfaea"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "7e3021fe9c5c427a6bd2474cb0723ea987599b8196e7d5a5474d728877465b9c"
            }
          }
        },
        {
          "subject": 10,
          "file": "s10.npz",
          "historical_file_sha256": "c93b9004b501cbe03d36de086326c24e6356ee6e242151419d1e1b09c066ca21",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                60,
                8,
                1100
              ],
              "sha256": "e9f834a2fc3ebad14d62f21e1739c9cd59f96f1035ace16988a7ba691044193b"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "97884659d6e194d197666ed189a401cfaf2664d04c9d7382c853942b7cd89915"
            },
            "onsets": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "e5c76a27b193a4a6ec93635516a3e22447376e3f76e6255b29d159fb22e080ba"
            },
            "trial_ids": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "94544eec000f8d61aedd8be5af49df370ce407ca3b9fc0e53652e66c875b2e73"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "42dc78928a4912a29a00de856152da89327aa8f9cf9a3905485e44f13e411e86"
            }
          }
        },
        {
          "subject": 11,
          "file": "s11.npz",
          "historical_file_sha256": "ed264cf4b030aa1abcacbb4c070b204106215edcb933750d494822dc5d6660ce",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                60,
                8,
                1100
              ],
              "sha256": "9c79526cac0aa7d86ad002bb971fb4521459d6b6c296893fa0b69d0ebe286b2e"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "97884659d6e194d197666ed189a401cfaf2664d04c9d7382c853942b7cd89915"
            },
            "onsets": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "1058a852acac49d94709280eca544cc0da009e9e48cea07805fe0d30ddb9ba1f"
            },
            "trial_ids": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "08e597d8849fb9ddcc0d60287fe388d9519685db87af1ee79c72664f171d6764"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "2d4b4abbf39ffe291a1640643df1c80b3d01e68c98bea509fe59933e33e04829"
            }
          }
        },
        {
          "subject": 12,
          "file": "s12.npz",
          "historical_file_sha256": "29df0a456fa5c1c742238f0e82b5f34165781a1bcbc3cd15aa63f7b21faf281f",
          "arrays": {
            "X": {
              "dtype": "<f4",
              "shape": [
                60,
                8,
                1100
              ],
              "sha256": "e6350cccd3e5ed8073ec08aba85dcccec8a05d3b0e392204b59128b55383acad"
            },
            "block": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "97884659d6e194d197666ed189a401cfaf2664d04c9d7382c853942b7cd89915"
            },
            "onsets": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "9fcd74b7c1e719fb7729aedd878b10d250f3f24779e920d03d2e30186c806ead"
            },
            "trial_ids": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "c5dcc11024ba324e55435b67ee75b96ec0d4d8cc20c8117b11c50ff65a909096"
            },
            "y": {
              "dtype": "<i8",
              "shape": [
                60
              ],
              "sha256": "e0f3bd9ba8b31331ed6983ad4f157d9dc97d9a5c48d314dd77ad465aa183d0c6"
            }
          }
        }
      ]
    }
  }
}
"""

# Official zero-based trial labels for each Thielen participant, in acquisition
# order. A through T encode classes 0 through 19. Castillos labels are in its
# manifest and are one-based there.
THIELEN_LABELS = (
    "EQRKHICGSJFMTDLPNOBATPHJCIEMRQAKFODGNLSBBOLNAFQRECPJGHSIDMTKFRDEPOCIGHASTKQJLMNBAEODRBNIKCGTSMJPLFHQ",  # 1
    "MJEDRAKFGHSPIQBCOLNTISHTFLAKRNOGCJBQPEDMTLFGHRIMOSDCNQAPBKEJGDOFCKSLRTMHQBJAPINEAMNGDECORFBIPHLQJKTS",  # 2
    "KHCBPIDEFQNGTSOAMJLRTGQFRDJIPLMEAHONSCBKRJDETFPGKMQBALONICHSETBMDAIQJPRKSFOHNGLCKLEBCAMPDGNTFJOHIRQS",  # 3
    "LIDCQJEFGROHTPABNKMSHRGSEKJQMNFBIAPOTDCLSKEFGQHLNRCBMPOAJDITFCNEBJRKQSLTGPAIOHMDLMFCDBNQEAHOGKPIJSRT",  # 4
    "LIDCQJEFGROHTPABNKMSHRGSEKJQMNFBIAPOTDCLSKEFGQHLNRCBMPOAJDITFCNEBJRKQSLTGPAIOHMDLMFCDBNQEAHOGKPIJSRT",  # 5
    "LIDCQJEFGROHTPABNKMSHRGSEKJQMNFBIAPOTDCLSKEFGQHLNRCBMPOAJDITFCNEBJRKQSLTGPAIOHMDLMFCDBNQEAHOGKPIJSRT",  # 6
    "KHCBPIDEFQNGTSOAMJLRTGQFRDJIPLMEAHONSCBKRJDETFPGKMQBALONICHSETBMDAIQJPRKSFOHNGLCKLEBCAMPDGNTFJOHIRQS",  # 7
    "JFDBPGNOMQRAHECLITSKTGOCNHKPQIRBFSJLMDAESCIGRDPEKJFQMHTLBONAAPCQGRSNMIBKHFLEDOTJQNPMAGEBJCRILTKHSDFO",  # 8
    "LIDCQJEFGROHTPABNKMSHRGSEKJQMNFBIAPOTDCLSKEFGQHLNRCBMPOAJDITFCNEBJRKQSLTGPAIOHMDLMFCDBNQEAHOGKPIJSRT",  # 9
    "KHCBPIDEFQNGTSOAMJLRTGQFRDJIPLMEAHONSCBKRJDETFPGKMQBALONICHSETBMDAIQJPRKSFOHNGLCKLEBCAMPDGNTFJOHIRQS",  # 10
    "LIDCQJEFGROHTPABNKMSHRGSEKJQMNFBIAPOTDCLSKEFGQHLNRCBMPOAJDITFCNEBJRKQSLTGPAIOHMDLMFCDBNQEAHOGKPIJSRT",  # 11
    "LIDCQJEFGROHTPABNKMSHRGSEKJQMNFBIAPOTDCLSKEFGQHLNRCBMPOAJDITFCNEBJRKQSLTGPAIOHMDLMFCDBNQEAHOGKPIJSRT",  # 12
    "LIDCQJEFGROHTPABNKMSHRGSEKJQMNFBIAPOTDCLSKEFGQHLNRCBMPOAJDITFCNEBJRKQSLTGPAIOHMDLMFCDBNQEAHOGKPIJSRT",  # 13
    "RBHFQCODJTIEPLGSKANMOBPFQRMLHAJGEKTDCNSIPMOLTFDAIBQHKSJGRCENJPDMNHLBOKRCIQSTAGFEMOHNJRBDAFPKTILSQCEG",  # 14
    "QAGEPBNCTISHDOKFRJMLTNAOEPQLKGIFDJSCBMRHOLNKSETCHAPGJRIFQBDMIOCLMGKANJQBHPTRSFEDTLNGMIQACEOJSHKRPBDF",  # 15
    "LIDCQJEFGROHTPABNKMSHRGSEKJQMNFBIAPOTDCLSKEFGQHLNRCBMPOAJDITFCNEBJRKQSLTGPAIOHMDLMFCDBNQEAHOGKPIJSRT",  # 16
    "RBHFQCODJTIEPLGSKANMOBPFQRMLHAJGEKTDCNSIPMOLTFDAIBQHKSJGRCENJPDMNHLBOKRCIQSTAGFEMOHNJRBDAFPKTILSQCEG",  # 17
    "KHCBPIDEFQNGTSOAMJLRTGQFRDJIPLMEAHONSCBKRJDETFPGKMQBALONICHSETBMDAIQJPRKSFOHNGLCKLEBCAMPDGNTFJOHIRQS",  # 18
    "LIDCQJEFGROHTPABNKMSHRGSEKJQMNFBIAPOTDCLSKEFGQHLNRCBMPOAJDITFCNEBJRKQSLTGPAIOHMDLMFCDBNQEAHOGKPIJSRT",  # 19
    "JGBATOHCDEPMFSRNLIKQSFPEQCITHOKLDGNMRBAJQICTDSEOFJLPAKNMHBGRDSALCHPIOQJRETNGMFKBJKDABLTOCFMSEINGHQPR",  # 20
    "RBHFQCODJTIEPLGSKANMOBPFQRMLHAJGEKTDCNSIPMOLTFDAIBQHKSJGRCENJPDMNHLBOKRCIQSTAGFEMOHNJRBDAFPKTILSQCEG",  # 21
    "PFQDSOMCGHEIBLTARJNKRLMANOJFEIBGQPHTCDSKJFDBPGNOMQRAHECLITSKTGOCNHKPQIRBFSJLMDAESCIGRDPEKJFQMHTLBONA",  # 22
    "RBHFQCODJTIEPLGSKANMOBPFQRMLHAJGEKTDCNSIPMOLTFDAIBQHKSJGRCENJPDMNHLBOKRCIQSTAGFEMOHNJRBDAFPKTILSQCEG",  # 23
    "LIDCQJEFGROHTPABNKMSHRGSEKJQMNFBIAPOTDCLSKEFGQHLNRCBMPOAJDITFCNEBJRKQSLTGPAIOHMDLMFCDBNQEAHOGKPIJSRT",  # 24
    "JGBATOHCDEPMFSRNLIKQSFPEQCITHOKLDGNMRBAJQICTDSEOFJLPAKNMHBGRDSALCHPIOQJRETNGMFKBJKDABLTOCFMSEINGHQPR",  # 25
    "DHNLIJBAPOKRMQGETSFCECFHLSRBANGPMDKQJITODSRFLAJGOHNQPMECIBKTPJSTANDBRHQIOCGMELKFSBDNTCEPAFHJGLQORIKM",  # 26
    "PCRMBNFQELHIATDKJOGSJFDBPGNOMQRAHECLITSKTGOCNHKPQIRBFSJLMDAESCIGRDPEKJFQMHTLBONAAPCQGRSNMIBKHFLEDOTJ",  # 27
    "KHCBPIDEFQNGTSOAMJLRTGQFRDJIPLMEAHONSCBKRJDETFPGKMQBALONICHSETBMDAIQJPRKSFOHNGLCKLEBCAMPDGNTFJOHIRQS",  # 28
    "JGBATOHCDEPMFSRNLIKQSFPEQCITHOKLDGNMRBAJQICTDSEOFJLPAKNMHBGRJFDBPGNOMQRAHECLITSKTGOCNHKPQIRBFSJLMDAE",  # 29
    "JGBATOHCDEPMFSRNLIKQSFPEQCITHOKLDGNMRBAJQICTDSEOFJLPAKNMHBGRDSALCHPIOQJRETNGMFKBJKDABLTOCFMSEINGHQPR",  # 30
)
