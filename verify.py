# import json

# try:
#     # Check config.json
#     with open('sbert_model/config.json', 'r') as f:
#         config_data = json.load(f)
#         if 'pooling_mode' not in config_data:
#             print('config.json OK')
#         else:
#             print('ERROR: pooling_mode in config.json')
# except FileNotFoundError:
#     print('ERROR: config.json not found in sbert_model folder')

# try:
#     # Check sentence_bert_config.json
#     with open('sbert_model/sentence_bert_config.json', 'r') as f:
#         sbert_config_data = json.load(f)
#         if 'pooling_mode' in sbert_config_data:
#             print('sbert_config.json OK')
#         else:
#             print('ERROR: pooling_mode missing from sbert_config.json')
# except FileNotFoundError:
#     print('ERROR: sentence_bert_config.json not found in sbert_model folder')