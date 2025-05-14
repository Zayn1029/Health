import os
import glob
import pandas as pd
import numpy as np
import librosa
import librosa.display
import whisper
import nltk
# from nltk.tokenize import word_tokenize # Used by a function, ensure NLTK's punkt is available
from transformers import BertTokenizer, BertModel
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset, WeightedRandomSampler
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler # Added StandardScaler for handcrafted features
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score, roc_auc_score, precision_score, recall_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import time
import logging
import random # For setting seeds
import joblib # For saving the scaler

# --- Configuration Area ---
# Modify paths according to your actual setup
AUDIO_DIR = "240310_Production_Gandau-0100/"
SUBJECT_CSV_PATH = "/usr1/wayne1029/Project/Voice-Face-Aging-Prediction/integrated_features.csv" # This CSV should now contain Praat/openSMILE features
WHISPER_MODEL_PATH = "model/large-v2.pt" # Or standard model name like "large-v2"
BERT_MODEL_NAME = 'bert-base-chinese'     # Change if audio is not Chinese

# --- NEW: Define column names for your pre-extracted Praat/openSMILE features ---
# Replace these with the actual column names in your SUBJECT_CSV_PATH
# Example: HANDCRAFTED_FEATURE_COLUMNS = ['praat_F0_mean', 'praat_jitter', 'opensmile_mfcc1_mean', ...]
HANDCRAFTED_FEATURE_COLUMNS = [
    'f0_mean','f0_std','f0_min'
    ,'f0_max','f0_range','hnr_mean','hnr_std','jitter_local','jitter_rap'
    ,'jitter_ppq5','shimmer_local','shimmer_apq3',
    'shimmer_apq5','speech_rate','speech_duration_mean','speech_duration_std'
    ,'num_speech_segments','silence_duration_mean','silence_duration_std'
    ,'pause_rate','num_silence_segments','speech_ratio','total_duration',
    'f1_mean','f1_std','f2_mean','f2_std',
    'f3_mean','f3_std','F0semitoneFrom27.5Hz_sma3nz_amean','F0semitoneFrom27.5Hz_sma3nz_stddevNorm'
    ,'F0semitoneFrom27.5Hz_sma3nz_percentile20.0','F0semitoneFrom27.5Hz_sma3nz_percentile50.0'
    ,'F0semitoneFrom27.5Hz_sma3nz_percentile80.0','F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2',
    'F0semitoneFrom27.5Hz_sma3nz_meanRisingSlope','F0semitoneFrom27.5Hz_sma3nz_stddevRisingSlope'
    ,'F0semitoneFrom27.5Hz_sma3nz_meanFallingSlope','F0semitoneFrom27.5Hz_sma3nz_stddevFallingSlope'
    ,'loudness_sma3_amean','loudness_sma3_stddevNorm','loudness_sma3_percentile20.0',
    'loudness_sma3_percentile50.0','loudness_sma3_percentile80.0',
    'loudness_sma3_pctlrange0-2','loudness_sma3_meanRisingSlope','loudness_sma3_stddevRisingSlope'
    ,'loudness_sma3_meanFallingSlope','loudness_sma3_stddevFallingSlope',
    'spectralFlux_sma3_amean','spectralFlux_sma3_stddevNorm','mfcc1_sma3_amean',
    'mfcc1_sma3_stddevNorm','mfcc2_sma3_amean','mfcc2_sma3_stddevNorm','mfcc3_sma3_amean',
    'mfcc3_sma3_stddevNorm','mfcc4_sma3_amean','mfcc4_sma3_stddevNorm','jitterLocal_sma3nz_amean',
    'jitterLocal_sma3nz_stddevNorm','shimmerLocaldB_sma3nz_amean',
    'shimmerLocaldB_sma3nz_stddevNorm','HNRdBACF_sma3nz_amean','HNRdBACF_sma3nz_stddevNorm'
    ,'logRelF0-H1-H2_sma3nz_amean','logRelF0-H1-H2_sma3nz_stddevNorm','logRelF0-H1-A3_sma3nz_amean'
    ,'logRelF0-H1-A3_sma3nz_stddevNorm','F1frequency_sma3nz_amean',
    'F1frequency_sma3nz_stddevNorm','F1bandwidth_sma3nz_amean','F1bandwidth_sma3nz_stddevNorm',
    'F1amplitudeLogRelF0_sma3nz_amean','F1amplitudeLogRelF0_sma3nz_stddevNorm',
    'F2frequency_sma3nz_amean','F2frequency_sma3nz_stddevNorm',
    'F2bandwidth_sma3nz_amean','F2bandwidth_sma3nz_stddevNorm','F2amplitudeLogRelF0_sma3nz_amean',
    'F2amplitudeLogRelF0_sma3nz_stddevNorm','F3frequency_sma3nz_amean','F3frequency_sma3nz_stddevNorm'
    ,'F3bandwidth_sma3nz_amean','F3bandwidth_sma3nz_stddevNorm','F3amplitudeLogRelF0_sma3nz_amean',
    'F3amplitudeLogRelF0_sma3nz_stddevNorm','alphaRatioV_sma3nz_amean',
    'alphaRatioV_sma3nz_stddevNorm','hammarbergIndexV_sma3nz_amean',
    'hammarbergIndexV_sma3nz_stddevNorm','slopeV0-500_sma3nz_amean',
    'slopeV0-500_sma3nz_stddevNorm','slopeV500-1500_sma3nz_amean','slopeV500-1500_sma3nz_stddevNorm',
    'spectralFluxV_sma3nz_amean','spectralFluxV_sma3nz_stddevNorm',
    'mfcc1V_sma3nz_amean','mfcc1V_sma3nz_stddevNorm','mfcc2V_sma3nz_amean',
    'mfcc2V_sma3nz_stddevNorm','mfcc3V_sma3nz_amean','mfcc3V_sma3nz_stddevNorm','mfcc4V_sma3nz_amean',
    'mfcc4V_sma3nz_stddevNorm','alphaRatioUV_sma3nz_amean','hammarbergIndexUV_sma3nz_amean',
    'slopeUV0-500_sma3nz_amean','slopeUV500-1500_sma3nz_amean','spectralFluxUV_sma3nz_amean',
    'loudnessPeaksPerSec','VoicedSegmentsPerSec','MeanVoicedSegmentLengthSec',
    'StddevVoicedSegmentLengthSec','MeanUnvoicedSegmentLength','StddevUnvoicedSegmentLength',
    'equivalentSoundLevel_dBp'
]
# It's crucial that these columns exist in the CSV loaded by SUBJECT_CSV_PATH
# and contain numerical data.

# Early Stopping Parameters
EARLY_STOPPING_PATIENCE = 7
EARLY_STOPPING_METRIC = 'valid_f1_dementia' # Options: 'valid_auc', 'valid_f1_macro'

# Output Directories
OUTPUT_DIR = "output_kfold_s2d_cnn_handcrafted_scaled/" # New output directory
PREPROCESSED_FEATURES_DIR = os.path.join(OUTPUT_DIR, "preprocessed_features")
SPECTROGRAM_DIR = os.path.join(PREPROCESSED_FEATURES_DIR, "spectrograms")
BERT_EMBEDDING_DIR = os.path.join(PREPROCESSED_FEATURES_DIR, "bert_embeddings")
HANDCRAFTED_FEATURES_SCALER_PATH = os.path.join(PREPROCESSED_FEATURES_DIR, "handcrafted_features_scaler.pkl") # Path to save scaler

TRAINING_LOG_PATH = os.path.join(OUTPUT_DIR, "kfold_training_summary.csv")
OOF_CM_PATH = os.path.join(OUTPUT_DIR, "overall_oof_confusion_matrix.png")

# Audio Processing Parameters (Aligned with Speech2Dementia paper description)
TARGET_SAMPLE_RATE = 16000
N_MELS = 128            # Paper mentions Mel-spectrogram shape [128, 128, 1] (128 Mel bins)
HOP_LENGTH = 512
N_FFT = 2048
MAX_SPEC_LEN = 128      # Paper mentions Mel-spectrogram shape [128, 128, 1] (128 time frames)

# BERT Parameters
MAX_BERT_TOKEN_LEN = 128

# Training Parameters
SEED = 42 # Fixed random seed for reproducibility
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
LEARNING_RATE = 3e-5
NUM_EPOCHS_PER_FOLD = 30 # Paper mentioned validation accuracy plateaued around 15 epochs
K_FOLDS = 5              # Paper mentioned k=5 for cross-validation
L2_WEIGHT_DECAY = 2e-5   # Paper mentioned L2 regularization

# MLP for handcrafted features
HANDCRAFTED_MLP_OUTPUT_DIM = 64 # Example output dimension for the MLP processing handcrafted features

# --- Set Random Seeds ---
def set_seed(seed_value):
    """Sets the seed for reproducibility."""
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value) # if using multi-GPU.
    # For potentially more deterministic results, uncomment below (might impact performance)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False
    logging.info(f"Global random seed set to {seed_value}")

set_seed(SEED) # Set the seed at the beginning

# --- Logging Configuration ---
# Added filename and line number to log format for better debugging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s')

# --- NLTK Resource Download ---
def download_nltk_resources():
    """Downloads the NLTK 'punkt' tokenizer if not found."""
    try:
        nltk.data.find('tokenizers/punkt')
        logging.debug("NLTK 'punkt' tokenizer found.")
    except LookupError:
        logging.info("Downloading NLTK 'punkt' tokenizer...")
        try:
            nltk.download('punkt', quiet=True)
            logging.info("NLTK 'punkt' tokenizer downloaded successfully.")
        except Exception as e:
            logging.error(f"Failed to download NLTK 'punkt' tokenizer: {e}")

# --- Utility Functions ---
def ensure_dir(directory_path):
    """Creates a directory if it does not exist."""
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)
        logging.info(f"Created directory: {directory_path}")

#_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/
# --- 1. Load Subject Data ---
#_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/_/
def load_subject_data(csv_path, required_handcrafted_cols):
    """Loads subject demographic and label data from a CSV file,
       and verifies the presence and numeric type of handcrafted feature columns."""
    logging.info(f"Loading subject data from: {csv_path}")
    try:
        df = pd.read_csv(csv_path)
        # Ensure '系統案號' (Subject ID) column exists and format it
        if '系統案號' in df.columns:
            df['系統案號'] = df['系統案號'].astype(str).str.zfill(4)
        else:
            logging.error("'系統案號' (Subject ID) column not found in subject CSV.")
            return None
        # Ensure '分析結果' (Analysis Result / Label) column exists
        if '分析結果' not in df.columns:
            logging.error("'分析結果' (Label) column not found in subject CSV.")
            return None
        
        # --- Verify handcrafted feature columns ---
        missing_hc_cols = [col for col in required_handcrafted_cols if col not in df.columns]
        if missing_hc_cols:
            logging.error(f"Missing required handcrafted feature columns in {csv_path}: {missing_hc_cols}")
            return None
        # Ensure handcrafted columns are numeric, attempt conversion if not
        for col in required_handcrafted_cols:
            if not pd.api.types.is_numeric_dtype(df[col]):
                logging.warning(f"Column '{col}' is not numeric. Attempting conversion to numeric.")
                try:
                    df[col] = pd.to_numeric(df[col], errors='raise') # Raise error if conversion fails
                except ValueError as ve:
                    logging.error(f"Could not convert column '{col}' to numeric: {ve}. Please check data in CSV.")
                    return None # Stop if conversion fails
        
        logging.info(f"Loaded {len(df)} subjects initially. Handcrafted feature columns verified and are numeric.")
        return df
    except FileNotFoundError:
        logging.error(f"Subject CSV file not found: {csv_path}")
        return None
    except Exception as e:
        logging.error(f"Error loading subject CSV: {e}", exc_info=True)
        return None

# --- 2. Precompute and Save Features (Spectrograms, BERT) ---
# This function now also ensures handcrafted features are carried over from the input subject_df.
def preprocess_and_save_features(audio_dir, subject_df_with_handcrafted_features, whisper_model, bert_tokenizer, bert_model, handcrafted_feature_cols_list):
    """
    Processes audio files to extract Mel-spectrograms and text transcripts
    to extract BERT embeddings, saving them to disk.
    Carries over handcrafted features from the input DataFrame.
    Returns a DataFrame with metadata including paths to saved features and handcrafted features.
    """
    if subject_df_with_handcrafted_features is None:
        logging.error("Input subject DataFrame (with handcrafted features) is None. Skipping preprocessing.")
        return None

    ensure_dir(SPECTROGRAM_DIR)
    ensure_dir(BERT_EMBEDDING_DIR)
    processed_metadata = []
    audio_files = glob.glob(os.path.join(audio_dir, "*.wav"))
    logging.info(f"Found {len(audio_files)} WAV files for spectrogram/BERT preprocessing in {audio_dir}.")

    try:
        bert_embedding_dim_val = bert_model.config.hidden_size
    except AttributeError:
        logging.error("Could not get hidden_size from bert_model.config. Ensure bert_model is loaded correctly.")
        return None

    processed_count = 0
    skipped_count = 0
    error_count = 0

    for i, audio_path in enumerate(audio_files):
        filename = os.path.basename(audio_path)
        logging.debug(f"Processing file {i+1}/{len(audio_files)}: {filename}")

        try:
            subject_id_from_file = filename.split('_')[0]
            if not subject_id_from_file.isdigit() or len(subject_id_from_file) != 4:
                logging.warning(f"Filename {filename} format invalid (ID part). Expected 'XXXX_...'. Skipping.")
                skipped_count += 1
                continue
        except IndexError:
            logging.warning(f"Filename {filename} format invalid (cannot split by '_'). Skipping.")
            skipped_count += 1
            continue

        subject_info_row_df = subject_df_with_handcrafted_features[subject_df_with_handcrafted_features['系統案號'] == subject_id_from_file]
        if subject_info_row_df.empty:
            logging.warning(f"No subject info found for ID {subject_id_from_file} in the provided DataFrame. Skipping.")
            skipped_count += 1
            continue
        if len(subject_info_row_df) > 1:
             logging.warning(f"Multiple entries found for subject ID {subject_id_from_file}. Using the first one.")
        subject_info_row = subject_info_row_df.iloc[0]

        analysis_result = subject_info_row['分析結果']
        
        try:
            handcrafted_features_values = subject_info_row[handcrafted_feature_cols_list].to_dict()
        except KeyError as e:
            logging.error(f"Missing one or more required handcrafted feature columns for subject {subject_id_from_file} during metadata creation: {e}. Skipping this subject.")
            error_count +=1
            continue

        spec_save_path = os.path.join(SPECTROGRAM_DIR, f"{subject_id_from_file}.npy")
        bert_save_path = os.path.join(BERT_EMBEDDING_DIR, f"{subject_id_from_file}.npy")

        current_metadata_entry = {
            '系統案號': subject_id_from_file,
            '分析結果': analysis_result,
            'spectrogram_path': spec_save_path,
            'bert_embedding_path': bert_save_path,
            **handcrafted_features_values
        }

        if os.path.exists(spec_save_path) and os.path.exists(bert_save_path):
            logging.debug(f"Spectrogram and BERT for ID {subject_id_from_file} already exist. Appending metadata with handcrafted features.")
            processed_metadata.append(current_metadata_entry)
            processed_count += 1
            continue
        
        try:
            signal, sr = librosa.load(audio_path, sr=TARGET_SAMPLE_RATE, mono=True)
            mel_spec = librosa.feature.melspectrogram(y=signal, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS)
            log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)

            current_len = log_mel_spec.shape[1]
            if current_len > MAX_SPEC_LEN:
                log_mel_spec = log_mel_spec[:, :MAX_SPEC_LEN]
            elif current_len < MAX_SPEC_LEN:
                pad_width = MAX_SPEC_LEN - current_len
                log_mel_spec = np.pad(log_mel_spec, pad_width=((0, 0), (0, pad_width)), mode='constant')
            
            if log_mel_spec.shape != (N_MELS, MAX_SPEC_LEN):
                 logging.error(f"Spectrogram for {filename} final shape {log_mel_spec.shape} is incorrect after padding/truncation. Expected ({N_MELS}, {MAX_SPEC_LEN}). Skipping save for this file.")
                 error_count += 1
                 continue
            np.save(spec_save_path, log_mel_spec)

            transcription_result = whisper_model.transcribe(audio_path, language="zh")
            transcript_text = transcription_result['text'].strip() if transcription_result and transcription_result['text'] else ""
            if not transcript_text:
                logging.warning(f"Empty transcript for {filename}. Using zero vector for BERT embedding.")
                bert_embedding = np.zeros((bert_embedding_dim_val,))
            else:
                inputs = bert_tokenizer(transcript_text, return_tensors="pt", max_length=MAX_BERT_TOKEN_LEN, truncation=True, padding='max_length').to(DEVICE)
                with torch.no_grad():
                    outputs = bert_model(**inputs)
                bert_embedding = outputs.last_hidden_state[:, 0, :].squeeze().cpu().numpy()
            np.save(bert_save_path, bert_embedding)

            processed_metadata.append(current_metadata_entry)
            processed_count += 1
        except Exception as e:
            logging.error(f"Error processing audio/text for file {filename}: {e}", exc_info=True)
            error_count += 1
            if os.path.exists(spec_save_path): os.remove(spec_save_path) # Cleanup partial saves
            if os.path.exists(bert_save_path): os.remove(bert_save_path)
            continue

    logging.info(f"Spectrogram/BERT preprocessing finished. Successfully processed: {processed_count}, Skipped (format/no info): {skipped_count}, Errors: {error_count}")
    if not processed_metadata:
        logging.error("No data was successfully processed for spectrograms/BERT or added to metadata.")
        return None
    return pd.DataFrame(processed_metadata)

# --- 3. PyTorch Dataset ---
class SpeechDataset(Dataset):
    """PyTorch Dataset for loading precomputed spectrograms, BERT embeddings, and handcrafted features."""
    def __init__(self, metadata_df, handcrafted_feature_cols):
        self.metadata_df = metadata_df.reset_index(drop=True) # Ensure sequential index for iloc
        self.handcrafted_feature_cols = handcrafted_feature_cols
        # Validate required columns exist in the metadata
        required_cols = ['label_encoded', 'spectrogram_path', 'bert_embedding_path', '系統案號'] + self.handcrafted_feature_cols
        missing_cols = [col for col in required_cols if col not in self.metadata_df.columns]
        if missing_cols:
            raise ValueError(f"Metadata DataFrame is missing required columns: {missing_cols}")

    def __len__(self):
        return len(self.metadata_df)

    def __getitem__(self, idx):
        if not (0 <= idx < len(self.metadata_df)):
            # This should ideally not be hit if DataLoader and sampler are correct
            logging.error(f"Index {idx} is out of bounds for dataset with length {len(self.metadata_df)}.")
            raise IndexError(f"Index {idx} out of bounds for dataset.")
            
        row = self.metadata_df.iloc[idx]
        subject_id = row.get('系統案號', f'Unknown_ID_at_idx_{idx}') # For better error messages

        try:
            # Load spectrogram
            spectrogram = np.load(row['spectrogram_path'])
            # Load BERT embedding
            bert_embedding = np.load(row['bert_embedding_path'])
            # Load handcrafted features (these should be already scaled if scaling is applied globally)
            handcrafted_features_vector = row[self.handcrafted_feature_cols].values.astype(np.float32)

            # Validate spectrogram shape
            if spectrogram.shape != (N_MELS, MAX_SPEC_LEN):
                 logging.warning(f"Loaded spectrogram {row['spectrogram_path']} for ID {subject_id} has unexpected shape {spectrogram.shape}, expected ({N_MELS}, {MAX_SPEC_LEN}). Using zero spectrogram.")
                 spectrogram = np.zeros((N_MELS, MAX_SPEC_LEN)) # Fallback to prevent crash

        except FileNotFoundError as e:
            logging.error(f"A feature file was not found for ID {subject_id}: {e}. Returning zero tensors for all modalities.")
            spectrogram = np.zeros((N_MELS, MAX_SPEC_LEN))
            # Try to get BERT dim dynamically, fallback to default
            bert_dim = bert_model_instance.config.hidden_size if 'bert_model_instance' in globals() and bert_model_instance is not None else 768
            bert_embedding = np.zeros((bert_dim,))
            handcrafted_features_vector = np.zeros((len(self.handcrafted_feature_cols),), dtype=np.float32)
        except KeyError as e: # If a handcrafted feature column is missing from the row (should be caught earlier)
            logging.error(f"Missing one or more handcrafted feature columns in metadata row for ID {subject_id}: {e}. Returning zero tensor for handcrafted features.")
            # Attempt to load other features if possible, otherwise they might already be zero from a FileNotFoundError
            try: spectrogram = np.load(row['spectrogram_path'])
            except: spectrogram = np.zeros((N_MELS, MAX_SPEC_LEN))
            try: bert_embedding = np.load(row['bert_embedding_path'])
            except:
                bert_dim = bert_model_instance.config.hidden_size if 'bert_model_instance' in globals() and bert_model_instance is not None else 768
                bert_embedding = np.zeros((bert_dim,))
            handcrafted_features_vector = np.zeros((len(self.handcrafted_feature_cols),), dtype=np.float32)
        except Exception as e: # Catch-all for other unexpected errors
            logging.error(f"Unexpected error loading features for ID {subject_id} (index {idx}): {e}", exc_info=True)
            spectrogram = np.zeros((N_MELS, MAX_SPEC_LEN))
            bert_dim = bert_model_instance.config.hidden_size if 'bert_model_instance' in globals() and bert_model_instance is not None else 768
            bert_embedding = np.zeros((bert_dim,))
            handcrafted_features_vector = np.zeros((len(self.handcrafted_feature_cols),), dtype=np.float32)

        # Add channel dimension for CNN: [N_MELS, MAX_SPEC_LEN] -> [1, N_MELS, MAX_SPEC_LEN]
        spectrogram = np.expand_dims(spectrogram, axis=0)
        label = row['label_encoded']

        # Convert to PyTorch tensors
        return {
            'spectrogram': torch.tensor(spectrogram, dtype=torch.float32),
            'bert_embedding': torch.tensor(bert_embedding, dtype=torch.float32),
            'handcrafted_features': torch.tensor(handcrafted_features_vector, dtype=torch.float32),
            'label': torch.tensor(label, dtype=torch.float32) # Target for BCEWithLogitsLoss
        }

# --- Helper Function: Calculate CNN Output Dimension ---
def _calculate_cnn_output_dim(cnn_module, num_mels, max_spec_len):
    """Calculates the flattened output dimension of the given CNN module."""
    # Create a dummy input tensor with the expected shape [Batch, Channels, Height, Width]
    dummy_input = torch.randn(1, 1, num_mels, max_spec_len) # Batch size 1, 1 input channel
    cnn_module.eval() # Set the module to evaluation mode (disables dropout, etc.)
    with torch.no_grad(): # Disable gradient calculations for this dummy pass
        output = cnn_module(dummy_input)
    # The output after the Flatten layer should be 2D: [Batch_size, Features]
    if output.ndim != 2:
        raise ValueError(f"CNN module output is not 2D after passing dummy input. Actual shape: {output.shape}. Ensure the CNN architecture correctly ends with a Flatten layer.")
    return output.shape[1] # Return the number of features (second dimension)

# --- CNN Architecture (Based on Speech2Dementia Paper) ---
def get_speech2dementia_paper_cnn(input_channels=1):
    """
    Implements the CNN architecture as described or inferred from the Speech2Dementia paper
    for processing Mel-spectrograms.
    Input shape assumed: [Batch, 1, 128, 128] (N_MELS=128, MAX_SPEC_LEN=128)
    """
    cnn = nn.Sequential(
        # Layer 1: Convolution -> ReLU -> Max Pooling
        nn.Conv2d(input_channels, 32, kernel_size=3, stride=1, padding=1), # Output: [B, 32, 128, 128]
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2), # Output: [B, 32, 64, 64]

        # Layer 2: Convolution -> ReLU -> Max Pooling
        nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1), # Output: [B, 64, 64, 64]
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2), # Output: [B, 64, 32, 32]

        # Final Pooling (to fixed size) and Flattening
        nn.AdaptiveAvgPool2d((1,1)), # Reduces spatial dimensions to 1x1 -> Output: [B, 64, 1, 1]
        nn.Flatten()                 # Flattens to -> Output: [B, 64]
    )
    return cnn

# --- 4. Multi-Modal Deep Learning Model (Now includes Handcrafted Features) ---
class MultiModalDementiaModel(nn.Module):
    """
    Combines audio (CNN from spectrograms), text (MLP on BERT embeddings),
    and handcrafted acoustic features (MLP) for dementia classification.
    """
    def __init__(self, num_mels_config, max_spec_len_config, bert_embedding_dim, 
                 handcrafted_feature_dim, handcrafted_mlp_out_dim, # Parameters for handcrafted features
                 num_classes=1, cnn_definition_func=None):
        super(MultiModalDementiaModel, self).__init__()

        # --- Audio CNN Branch (Spectrograms) ---
        if cnn_definition_func: # Allow using a custom CNN definition
            logging.info(f"Using custom CNN definition function: {cnn_definition_func.__name__}")
            self.audio_cnn = cnn_definition_func(input_channels=1)
        else:
            # Default to the Speech2Dementia paper's CNN architecture
            logging.info("Using Speech2Dementia paper's CNN architecture as default for spectrograms.")
            self.audio_cnn = get_speech2dementia_paper_cnn(input_channels=1)
        # Dynamically calculate the output dimension of the chosen CNN
        self.cnn_output_dim = _calculate_cnn_output_dim(self.audio_cnn, num_mels_config, max_spec_len_config)
        logging.info(f"Spectrogram CNN output dimension: {self.cnn_output_dim}")

        # --- Text MLP Branch (BERT Embeddings) ---
        self.text_mlp = nn.Sequential(
            nn.Linear(bert_embedding_dim, 256), 
            nn.ReLU(), 
            nn.Dropout(0.1), # Dropout rate from your original model
            nn.Linear(256, 128), 
            nn.ReLU()
        )
        text_mlp_output_dim = 128 # Output dimension of the text MLP
        logging.info(f"Text MLP output dimension: {text_mlp_output_dim}")

        # --- Handcrafted Acoustic Features MLP Branch ---
        self.handcrafted_acoustic_mlp = nn.Sequential(
            nn.Linear(handcrafted_feature_dim, 128), # Input: raw handcrafted feature vector
            nn.ReLU(),
            nn.Dropout(0.2), # Potentially lower dropout for these engineered features
            nn.Linear(128, handcrafted_mlp_out_dim), # Project to a defined dimension
            nn.ReLU()
        )
        logging.info(f"Handcrafted features MLP output dimension: {handcrafted_mlp_out_dim}")

        # --- Fusion and Classifier ---
        # Calculate total dimension after concatenating features from all three branches
        self.fusion_dim = self.cnn_output_dim + text_mlp_output_dim + handcrafted_mlp_out_dim
        logging.info(f"Total fusion dimension for classifier: {self.fusion_dim} (CNN: {self.cnn_output_dim} + Text: {text_mlp_output_dim} + Handcrafted: {handcrafted_mlp_out_dim})")
        
        # Final classifier layers
        self.classifier = nn.Sequential(
            nn.Linear(self.fusion_dim, 128), 
            nn.ReLU(), 
            nn.Dropout(0.5), # Higher dropout from your original model for the main classifier
            nn.Linear(128, num_classes) # Output layer for binary classification (logits)
        )

    def forward(self, spectrogram, bert_embedding, handcrafted_features): # Added handcrafted_features
        """Forward pass through the model."""
        # Process spectrogram features
        audio_features = self.audio_cnn(spectrogram)
        # Process BERT embedding features
        text_features = self.text_mlp(bert_embedding)
        # Process handcrafted acoustic features
        processed_handcrafted_features = self.handcrafted_acoustic_mlp(handcrafted_features)

        # Concatenate features from all modalities along the feature dimension (dim=1)
        fused_features = torch.cat((audio_features, text_features, processed_handcrafted_features), dim=1)
        
        # Classify the fused features
        output = self.classifier(fused_features) # Logits output
        return output

# --- 5. K-Fold Cross-Validation Training Loop ---
def run_kfold_training(processed_metadata_df, label_encoder_instance, 
                       handcrafted_feature_cols_list, # Pass the list of handcrafted feature column names
                       cnn_def_to_use_func=None):
    """Performs K-Fold cross-validation training and evaluation, now including handcrafted features."""
    kf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
    fold_results_list = [] # Stores metrics for each fold
    
    # For overall Out-of-Fold (OOF) evaluation
    all_oof_true_labels = []
    all_oof_pred_labels_binary = []

    # Determine BERT embedding dimension
    try:
        sample_bert_path = processed_metadata_df['bert_embedding_path'].iloc[0]
        bert_embedding_dim_val = np.load(sample_bert_path).shape[0]
        logging.info(f"Detected BERT embedding dimension: {bert_embedding_dim_val}")
    except Exception as e:
        logging.error(f"Could not determine BERT embedding dimension from sample file: {e}. Assuming 768.")
        bert_embedding_dim_val = 768 # Common BERT-base size
    
    # Determine handcrafted feature dimension
    handcrafted_feature_dim_val = len(handcrafted_feature_cols_list)
    logging.info(f"Using handcrafted feature dimension: {handcrafted_feature_dim_val} (from {len(handcrafted_feature_cols_list)} columns)")

    # Get encoded label for 'Dementia' for specific metrics
    dementia_label_name = 'Dementia'
    try:
        dementia_encoded_label_val = int(label_encoder_instance.transform([dementia_label_name])[0])
        logging.info(f"'{dementia_label_name}' is encoded as label: {dementia_encoded_label_val}")
    except ValueError: # If 'Dementia' is not among the classes
        logging.warning(f"Label '{dementia_label_name}' not found in LabelEncoder classes: {list(label_encoder_instance.classes_)}. Dementia-specific metrics will be affected.")
        dementia_encoded_label_val = -1 # Indicates not found or not applicable
    
    labels_for_kfold_split = processed_metadata_df['label_encoded'].values

    # --- K-Fold Loop ---
    for fold_num, (train_indices, val_indices) in enumerate(kf.split(processed_metadata_df, labels_for_kfold_split)):
        fold_count_str = f"Fold {fold_num+1}/{K_FOLDS}"
        logging.info(f"\n===== {fold_count_str} =====")

        # --- Data Preparation for current fold ---
        train_metadata_fold_df = processed_metadata_df.iloc[train_indices]
        val_metadata_fold_df = processed_metadata_df.iloc[val_indices]
        # Pass the list of handcrafted feature columns to the Dataset
        train_dataset_fold = SpeechDataset(train_metadata_fold_df, handcrafted_feature_cols_list)
        val_dataset_fold = SpeechDataset(val_metadata_fold_df, handcrafted_feature_cols_list)

        # --- WeightedRandomSampler for Training DataLoader ---
        logging.info(f"{fold_count_str}: Setting up WeightedRandomSampler...")
        train_labels_in_fold = train_metadata_fold_df['label_encoded'].values.astype(int)
        class_counts_in_fold = np.bincount(train_labels_in_fold, minlength=len(label_encoder_instance.classes_))
        
        train_sampler_for_loader = None
        shuffle_for_train_loader = True # Default to shuffle if no sampler

        # Enable sampler only if there are at least 2 classes and no class has zero samples
        if len(label_encoder_instance.classes_) >= 2 and len(class_counts_in_fold) >= 2 and not np.any(class_counts_in_fold == 0):
            class_weights_for_fold = 1. / class_counts_in_fold
            sample_weights_for_fold = np.array([class_weights_for_fold[label] for label in train_labels_in_fold])
            train_sampler_for_loader = WeightedRandomSampler(torch.from_numpy(sample_weights_for_fold).double(), 
                                                             num_samples=len(sample_weights_for_fold), replacement=True)
            shuffle_for_train_loader = False # Shuffle must be False when a sampler is used
            logging.info(f"{fold_count_str}: WeightedRandomSampler enabled. Class counts: {class_counts_in_fold}, Calculated weights: {class_weights_for_fold}")
        else:
            logging.warning(f"{fold_count_str}: Training data has issues for weighted sampling (e.g., <2 classes, or zero counts: {class_counts_in_fold}). Weighted sampling skipped. Using standard shuffling.")

        # Create DataLoaders
        train_loader = DataLoader(train_dataset_fold, batch_size=BATCH_SIZE, sampler=train_sampler_for_loader, 
                                  shuffle=shuffle_for_train_loader, num_workers=2, 
                                  pin_memory=DEVICE.type == 'cuda', drop_last=bool(train_sampler_for_loader))
        val_loader = DataLoader(val_dataset_fold, batch_size=BATCH_SIZE, shuffle=False, 
                                num_workers=2, pin_memory=DEVICE.type == 'cuda')

        # --- Model Initialization for current fold ---
        model = MultiModalDementiaModel(
            num_mels_config=N_MELS, max_spec_len_config=MAX_SPEC_LEN,
            bert_embedding_dim=bert_embedding_dim_val,
            handcrafted_feature_dim=handcrafted_feature_dim_val,      # Pass handcrafted feature dimension
            handcrafted_mlp_out_dim=HANDCRAFTED_MLP_OUTPUT_DIM, # Pass MLP output dim for handcrafted
            num_classes=1, # Binary classification
            cnn_definition_func=cnn_def_to_use_func
        ).to(DEVICE)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=L2_WEIGHT_DECAY)

        # --- Early Stopping & Best Model Tracking for current fold ---
        current_best_val_metric = -np.inf
        epochs_since_last_improvement = 0
        actual_best_epoch_num = 0
        # Initialize with NaNs to clearly indicate if no valid metric was ever recorded or improved upon
        metrics_at_best_epoch = {
            'train_loss': np.nan, 'train_f1_macro': np.nan, 'valid_loss': np.nan, 
            'valid_acc': np.nan, 'valid_auc': np.nan, 'valid_f1_dementia': np.nan, 
            'valid_precision_dementia': np.nan, 'valid_recall_dementia': np.nan, 'valid_f1_macro': np.nan
        }
        model_save_path_for_fold = os.path.join(OUTPUT_DIR, f"model_fold_{fold_num+1}_best_weights.pth")
        metrics_at_last_completed_epoch = metrics_at_best_epoch.copy()


        # --- Epoch Loop for current fold ---
        for epoch_num in range(NUM_EPOCHS_PER_FOLD):
            epoch_count_str = f"Epoch {epoch_num+1}/{NUM_EPOCHS_PER_FOLD}"
            # --- Training Phase ---
            model.train()
            current_epoch_train_loss = 0.0
            current_epoch_train_true_labels, current_epoch_train_pred_labels = [], []
            for batch_data in train_loader:
                # Unpack all features, including handcrafted
                specs = batch_data['spectrogram'].to(DEVICE)
                embeddings = batch_data['bert_embedding'].to(DEVICE)
                hc_features = batch_data['handcrafted_features'].to(DEVICE) # Get handcrafted features
                labels = batch_data['label'].to(DEVICE).unsqueeze(1)

                optimizer.zero_grad()
                outputs_logits = model(specs, embeddings, hc_features) # Pass handcrafted features to model
                loss = criterion(outputs_logits, labels)
                loss.backward()
                optimizer.step()

                current_epoch_train_loss += loss.item() * specs.size(0)
                preds_binary = (torch.sigmoid(outputs_logits) > 0.5).float()
                current_epoch_train_true_labels.extend(labels.cpu().numpy().flatten())
                current_epoch_train_pred_labels.extend(preds_binary.cpu().numpy().flatten())
            
            num_train_samples_in_epoch = len(current_epoch_train_true_labels)
            avg_epoch_train_loss = current_epoch_train_loss / num_train_samples_in_epoch if num_train_samples_in_epoch > 0 else np.nan
            
            y_true_train_epoch = np.array(current_epoch_train_true_labels)
            y_pred_train_epoch = np.array(current_epoch_train_pred_labels)
            f1_train_macro_epoch = f1_score(y_true_train_epoch, y_pred_train_epoch, average='macro', zero_division=0) if num_train_samples_in_epoch > 0 else np.nan

            # --- Validation Phase ---
            model.eval()
            current_epoch_val_loss = 0.0
            current_epoch_val_true_labels, current_epoch_val_pred_labels, current_epoch_val_pred_probas = [], [], []
            with torch.no_grad():
                for batch_data in val_loader:
                    specs = batch_data['spectrogram'].to(DEVICE)
                    embeddings = batch_data['bert_embedding'].to(DEVICE)
                    hc_features = batch_data['handcrafted_features'].to(DEVICE) # Get handcrafted features
                    labels = batch_data['label'].to(DEVICE).unsqueeze(1)

                    outputs_logits = model(specs, embeddings, hc_features) # Pass handcrafted features
                    loss = criterion(outputs_logits, labels)
                    current_epoch_val_loss += loss.item() * specs.size(0)
                    
                    probs = torch.sigmoid(outputs_logits)
                    preds_binary = (probs > 0.5).float()
                    current_epoch_val_true_labels.extend(labels.cpu().numpy().flatten())
                    current_epoch_val_pred_labels.extend(preds_binary.cpu().numpy().flatten())
                    current_epoch_val_pred_probas.extend(probs.cpu().numpy().flatten())

            avg_epoch_val_loss = current_epoch_val_loss / len(val_loader.dataset) if len(val_loader.dataset) > 0 else np.nan
            y_true_val_epoch = np.array(current_epoch_val_true_labels)
            y_pred_val_epoch = np.array(current_epoch_val_pred_labels)
            y_proba_val_epoch = np.array(current_epoch_val_pred_probas)
            
            # Calculate validation metrics for the current epoch
            val_metrics_this_epoch = metrics_at_best_epoch.copy() # Initialize with NaNs
            val_metrics_this_epoch['train_loss'] = avg_epoch_train_loss
            val_metrics_this_epoch['train_f1_macro'] = f1_train_macro_epoch
            val_metrics_this_epoch['valid_loss'] = avg_epoch_val_loss

            if len(y_true_val_epoch) > 0:
                val_metrics_this_epoch['valid_acc'] = accuracy_score(y_true_val_epoch, y_pred_val_epoch)
                unique_true_val_labels = np.unique(y_true_val_epoch)
                if len(unique_true_val_labels) > 1: # Need at least 2 classes for AUC and full report
                    try:
                        val_metrics_this_epoch['valid_auc'] = roc_auc_score(y_true_val_epoch, y_proba_val_epoch)
                    except ValueError as e_auc: # Handles cases like all predictions being one class
                        logging.warning(f"{fold_count_str}, {epoch_count_str}: AUC calculation error: {e_auc}")
                    
                    report_dict_val = classification_report(y_true_val_epoch, y_pred_val_epoch, 
                                                            labels=np.arange(len(label_encoder_instance.classes_)), 
                                                            target_names=label_encoder_instance.classes_, 
                                                            output_dict=True, zero_division=0)
                    val_metrics_this_epoch['valid_f1_macro'] = report_dict_val['macro avg']['f1-score']
                    if dementia_label_name in report_dict_val: # Check if 'Dementia' key exists
                        val_metrics_this_epoch['valid_f1_dementia'] = report_dict_val[dementia_label_name]['f1-score']
                        val_metrics_this_epoch['valid_precision_dementia'] = report_dict_val[dementia_label_name]['precision']
                        val_metrics_this_epoch['valid_recall_dementia'] = report_dict_val[dementia_label_name]['recall']
                else: # Only one class in true validation labels
                    logging.warning(f"{fold_count_str}, {epoch_count_str}: Only one class ({unique_true_val_labels}) in validation true labels. Some metrics may be NaN or uninformative.")
                    if len(y_pred_val_epoch) > 0: # Still calculate F1 macro if predictions exist
                        val_metrics_this_epoch['valid_f1_macro'] = f1_score(y_true_val_epoch, y_pred_val_epoch, average='macro', zero_division=0)
            
            metrics_at_last_completed_epoch = val_metrics_this_epoch.copy() # Store for this epoch

            # Log current epoch's performance
            logging.info(
                f"{fold_count_str}, {epoch_count_str} - "
                f"Tr L: {val_metrics_this_epoch['train_loss']:.4f}, Tr F1(M): {val_metrics_this_epoch['train_f1_macro']:.4f} | "
                f"Val L: {val_metrics_this_epoch['valid_loss']:.4f}, Val Acc: {val_metrics_this_epoch['valid_acc']:.4f}, "
                f"Val AUC: {val_metrics_this_epoch['valid_auc']:.4f}, Val F1(D): {val_metrics_this_epoch['valid_f1_dementia']:.4f}, "
                f"Val F1(M): {val_metrics_this_epoch['valid_f1_macro']:.4f}"
            )

            # --- Early Stopping Logic ---
            metric_for_early_stopping = val_metrics_this_epoch.get(EARLY_STOPPING_METRIC, np.nan)
            
            if not np.isnan(metric_for_early_stopping): # Only proceed if the metric is a valid number
                if metric_for_early_stopping > current_best_val_metric:
                    current_best_val_metric = metric_for_early_stopping
                    epochs_since_last_improvement = 0
                    actual_best_epoch_num = epoch_num + 1
                    metrics_at_best_epoch = val_metrics_this_epoch.copy() # Save all metrics of this best epoch
                    torch.save(model.state_dict(), model_save_path_for_fold)
                    logging.info(f"{fold_count_str}: Early stopping metric ({EARLY_STOPPING_METRIC}) improved to {current_best_val_metric:.4f}. Model checkpoint saved.")
                else:
                    epochs_since_last_improvement += 1
                    logging.info(f"{fold_count_str}: Early stopping metric ({EARLY_STOPPING_METRIC}) did not improve for {epochs_since_last_improvement} epoch(s). Best score: {current_best_val_metric:.4f}")
            else: # Monitored metric is NaN
                epochs_since_last_improvement += 1
                logging.warning(f"{fold_count_str}, {epoch_count_str}: Early stopping metric '{EARLY_STOPPING_METRIC}' is NaN. Counting as no improvement ({epochs_since_last_improvement}/{EARLY_STOPPING_PATIENCE}).")

            if epochs_since_last_improvement >= EARLY_STOPPING_PATIENCE:
                logging.info(f"{fold_count_str}: Early stopping triggered after {epoch_num + 1} epochs due to no improvement for {EARLY_STOPPING_PATIENCE} consecutive epochs.")
                break # Exit epoch loop for this fold
        # --- End of Epoch Loop for current fold ---

        logging.info(f"{fold_count_str} finished training. Best epoch recorded: {actual_best_epoch_num if actual_best_epoch_num > 0 else 'N/A (no improvement or <1 epoch)'}. Best Valid {EARLY_STOPPING_METRIC} score: {current_best_val_metric if current_best_val_metric > -np.inf else np.nan:.4f}")

        # --- OOF Prediction using the best model for this fold ---
        if actual_best_epoch_num > 0 and os.path.exists(model_save_path_for_fold):
            logging.info(f"{fold_count_str}: Loading best model from epoch {actual_best_epoch_num} for OOF predictions...")
            # Re-initialize model structure to load state_dict
            best_model_for_oof_fold = MultiModalDementiaModel(
                N_MELS, MAX_SPEC_LEN, bert_embedding_dim_val, 
                handcrafted_feature_dim_val, HANDCRAFTED_MLP_OUTPUT_DIM, 
                1, cnn_def_to_use_func
            ).to(DEVICE)
            try:
                best_model_for_oof_fold.load_state_dict(torch.load(model_save_path_for_fold))
                best_model_for_oof_fold.eval()
                
                fold_oof_true_temp, fold_oof_pred_binary_temp = [], []
                with torch.no_grad():
                    for batch_data in val_loader: # Use the validation loader of the current fold
                        specs, embeddings, hc_features, labels = batch_data['spectrogram'].to(DEVICE), batch_data['bert_embedding'].to(DEVICE), batch_data['handcrafted_features'].to(DEVICE), batch_data['label'].to(DEVICE).unsqueeze(1)
                        outputs_logits = best_model_for_oof_fold(specs, embeddings, hc_features)
                        preds_binary = (torch.sigmoid(outputs_logits) > 0.5).float()
                        fold_oof_true_temp.extend(labels.cpu().numpy().flatten())
                        fold_oof_pred_binary_temp.extend(preds_binary.cpu().numpy().flatten())
                
                all_oof_true_labels.extend(fold_oof_true_temp)
                all_oof_pred_labels_binary.extend(fold_oof_pred_binary_temp)
                logging.info(f"{fold_count_str}: Collected {len(fold_oof_true_temp)} OOF predictions.")
            except Exception as e:
                logging.error(f"{fold_count_str}: Error during OOF prediction loading/inference: {e}", exc_info=True)
        else:
            logging.warning(f"{fold_count_str}: Skipping OOF predictions as no best model was saved (best_epoch={actual_best_epoch_num}, path={model_save_path_for_fold}).")

        # --- Store results for this fold ---
        # Use metrics from the best epoch if found, otherwise use metrics from the last completed epoch
        fold_result_entry = {'fold': fold_num + 1}
        if actual_best_epoch_num > 0: # An improvement was found and metrics_at_best_epoch is populated
            fold_result_entry['best_epoch'] = actual_best_epoch_num
            fold_result_entry.update(metrics_at_best_epoch)
        else: # No improvement, or training stopped early (e.g., after 1 epoch without improvement)
            fold_result_entry['best_epoch'] = epoch_num + 1 # Last completed epoch
            fold_result_entry.update(metrics_at_last_completed_epoch) # Metrics from the last epoch
            logging.warning(f"{fold_count_str}: No improvement recorded during training. Reporting metrics from last completed epoch ({epoch_num+1}).")
        fold_results_list.append(fold_result_entry)
    # --- End of K-Fold Loop ---

    if not fold_results_list:
        logging.error("No results were collected from any K-Fold training folds. Returning empty results.")
        return None, np.array([]), np.array([])

    # Convert list of dicts to DataFrame and return with OOF predictions
    return pd.DataFrame(fold_results_list), np.array(all_oof_true_labels), np.array(all_oof_pred_labels_binary)

# --- Main Execution Block ---
if __name__ == "__main__":
    main_start_time = time.time()

    # --- Setup ---
    ensure_dir(OUTPUT_DIR)
    ensure_dir(PREPROCESSED_FEATURES_DIR)
    download_nltk_resources()
    logging.info(f"Execution started.")
    logging.info(f"Using device: {DEVICE}")
    logging.info(f"Output directory set to: {OUTPUT_DIR}")
    # Global random seed is set at the top of the script

    # --- 1. Load Subject Data (now includes handcrafted feature column check) ---
    subject_df_raw = load_subject_data(SUBJECT_CSV_PATH, HANDCRAFTED_FEATURE_COLUMNS)
    if subject_df_raw is None or subject_df_raw.empty:
        exit("Exiting: Subject data failed to load, is empty, or missing required handcrafted feature columns.")
    subject_df_raw.dropna(subset=['分析結果'], inplace=True) # Ensure '分析結果' (label) is not NA
    if subject_df_raw.empty:
        logging.error("Subject data became empty after dropping rows with missing '分析結果'. Cannot proceed.")
        exit()
    logging.info(f"Loaded and initially cleaned subject data: {len(subject_df_raw)} entries remaining.")


    # --- 2. Load Pre-trained Models (Whisper, BERT) ---
    logging.info(f"Loading Whisper model: {WHISPER_MODEL_PATH}...")
    try:
        model_name_or_path = WHISPER_MODEL_PATH
        if not (os.path.exists(WHISPER_MODEL_PATH) and os.path.isfile(WHISPER_MODEL_PATH)):
            logging.warning(f"Local Whisper model file '{WHISPER_MODEL_PATH}' not found. Attempting to load '{model_name_or_path}' directly from Whisper library (e.g., 'large-v2').")
        whisper_model_instance = whisper.load_model(model_name_or_path, device=DEVICE)
        logging.info(f"Whisper model '{model_name_or_path}' loaded successfully.")
    except Exception as e:
        logging.error(f"Fatal error loading Whisper model: {e}.", exc_info=True)
        exit()

    logging.info(f"Loading BERT model and tokenizer: {BERT_MODEL_NAME}...")
    try:
        bert_tokenizer_instance = BertTokenizer.from_pretrained(BERT_MODEL_NAME)
        bert_model_instance = BertModel.from_pretrained(BERT_MODEL_NAME).to(DEVICE)
        bert_model_instance.eval() # Set BERT to evaluation mode
        logging.info("BERT model and tokenizer loaded successfully.")
    except Exception as e:
        logging.error(f"Fatal error loading BERT model/tokenizer: {e}.", exc_info=True)
        exit()

    # --- 3. Prepare Processed Metadata (Spectrograms, BERT embeddings, and Handcrafted Features) ---
    # Define a unique filename for processed metadata based on key parameters
    processed_metadata_filename = f"metadata_hc_nm{N_MELS}_ml{MAX_SPEC_LEN}_bt{MAX_BERT_TOKEN_LEN}.csv"
    processed_metadata_path = os.path.join(PREPROCESSED_FEATURES_DIR, processed_metadata_filename)
    
    if not os.path.exists(processed_metadata_path):
        logging.info(f"Processed metadata file not found at {processed_metadata_path}. Starting feature preprocessing (Spectrograms & BERT)...")
        # Pass subject_df_raw (which contains handcrafted features) and the list of their column names
        processed_metadata_df = preprocess_and_save_features(
            AUDIO_DIR, subject_df_raw, whisper_model_instance,
            bert_tokenizer_instance, bert_model_instance, HANDCRAFTED_FEATURE_COLUMNS
        )
        if processed_metadata_df is not None and not processed_metadata_df.empty:
            processed_metadata_df.to_csv(processed_metadata_path, index=False)
            logging.info(f"Saved processed metadata (including paths and handcrafted features) to {processed_metadata_path}")
        else:
            logging.error("Feature preprocessing (Spectrograms/BERT) failed or produced no data. Exiting.")
            exit()
    else:
        logging.info(f"Loading existing processed metadata from {processed_metadata_path}")
        processed_metadata_df = pd.read_csv(processed_metadata_path)
        if '系統案號' in processed_metadata_df.columns: # Ensure consistent type for subject ID
            processed_metadata_df['系統案號'] = processed_metadata_df['系統案號'].astype(str).str.zfill(4)
        # Verify that all required handcrafted feature columns are present in the loaded metadata
        missing_hc_in_loaded_meta = [col for col in HANDCRAFTED_FEATURE_COLUMNS if col not in processed_metadata_df.columns]
        if missing_hc_in_loaded_meta:
            logging.error(f"Loaded metadata from {processed_metadata_path} is missing required handcrafted feature columns: {missing_hc_in_loaded_meta}. Consider re-running preprocessing or checking the CSV.")
            exit() # Critical if these features are expected by the model

    # Final check on the processed_metadata_df
    if processed_metadata_df is None or processed_metadata_df.empty:
        logging.error("No processed metadata available after loading/preprocessing step. Exiting.")
        exit()
    
    # Drop rows with any missing essential data (feature paths, label, or any handcrafted feature)
    # This ensures data integrity before training.
    essential_cols_for_dropna = ['spectrogram_path', 'bert_embedding_path', '分析結果'] + HANDCRAFTED_FEATURE_COLUMNS
    processed_metadata_df.dropna(subset=essential_cols_for_dropna, inplace=True)
    if processed_metadata_df.empty:
        logging.error("Metadata became empty after dropping rows with missing essential columns (paths, label, or handcrafted features). Exiting.")
        exit()
    logging.info(f"Using {len(processed_metadata_df)} samples with complete metadata for training/evaluation.")

    # --- Scale Handcrafted Features ---
    if HANDCRAFTED_FEATURE_COLUMNS: # Only proceed if handcrafted features are defined
        logging.info(f"Scaling handcrafted features: {HANDCRAFTED_FEATURE_COLUMNS}")
        scaler = StandardScaler()
        # Fit the scaler on the handcrafted features and transform them in place
        processed_metadata_df[HANDCRAFTED_FEATURE_COLUMNS] = scaler.fit_transform(processed_metadata_df[HANDCRAFTED_FEATURE_COLUMNS])
        logging.info("Handcrafted features scaled using StandardScaler.")
        # Save the scaler for potential use during inference on new data
        try:
            joblib.dump(scaler, HANDCRAFTED_FEATURES_SCALER_PATH)
            logging.info(f"StandardScaler for handcrafted features saved to {HANDCRAFTED_FEATURES_SCALER_PATH}")
        except Exception as e_scaler_save:
            logging.error(f"Could not save StandardScaler: {e_scaler_save}")
    else:
        logging.info("No handcrafted feature columns defined. Skipping scaling.")


    # --- 4. Prepare Labels (Encoding) ---
    label_encoder = LabelEncoder()
    processed_metadata_df['label_encoded'] = label_encoder.fit_transform(processed_metadata_df['分析結果'])
    class_names_from_encoder = label_encoder.classes_
    logging.info(f"Target classes found: {list(class_names_from_encoder)}")
    logging.info(f"Class encoding map: {dict(zip(class_names_from_encoder, label_encoder.transform(class_names_from_encoder)))}")
    if len(class_names_from_encoder) < 2: # Check for at least two classes
        logging.error(f"Only one class found after encoding: {class_names_from_encoder}. Binary classification requires at least two distinct classes. Exiting.")
        exit()
    if 'Dementia' not in class_names_from_encoder: # Check for the specific 'Dementia' class
        logging.warning("'Dementia' class name not found in '分析結果' column. Dementia-specific metrics might be zero or misleading if this class is expected.")


    # --- 5. Run K-Fold Cross-Validation ---
    # Select the CNN architecture function to use for spectrograms
    # Defaulting to the Speech2Dementia paper's CNN as implemented in get_speech2dementia_paper_cnn
    cnn_to_use_for_training = get_speech2dementia_paper_cnn
    # To use a different custom CNN, assign its function here:
    # cnn_to_use_for_training = get_my_other_custom_cnn 

    logging.info(f"Starting {K_FOLDS}-Fold Cross-Validation...")
    logging.info(f"Training Parameters: Epochs/Fold={NUM_EPOCHS_PER_FOLD}, BatchSize={BATCH_SIZE}, LR={LEARNING_RATE}, L2 Reg={L2_WEIGHT_DECAY}")
    logging.info(f"Early Stopping: Patience={EARLY_STOPPING_PATIENCE}, Monitoring Metric='{EARLY_STOPPING_METRIC}'")
    logging.info(f"Using CNN architecture for spectrograms: '{cnn_to_use_for_training.__name__ if cnn_to_use_for_training else 'Not Specified (Using Model Default)'}'")
    
    # Run the training and get fold results and OOF predictions
    kfold_results_df, overall_oof_true, overall_oof_pred = run_kfold_training(
        processed_metadata_df,
        label_encoder,
        HANDCRAFTED_FEATURE_COLUMNS, # Pass the list of handcrafted feature column names
        cnn_def_to_use_func=cnn_to_use_for_training
    )

    # --- 6. Summarize K-Fold and OOF Results ---
    if kfold_results_df is not None and not kfold_results_df.empty:
        logging.info(f"\n--- K-Fold Cross-Validation Summary ({K_FOLDS} Folds, based on best/last epoch per fold) ---")
        
        # Define which columns to average (must be numeric)
        metric_columns_to_summarize = [
            'best_epoch', 'train_loss', 'train_f1_macro', 'valid_loss', 'valid_acc', 'valid_auc',
            'valid_f1_dementia', 'valid_precision_dementia', 'valid_recall_dementia',
            'valid_f1_macro'
        ]
        # Filter out columns that might not exist if metrics were always NaN for all folds
        existing_metric_columns_in_results = [col for col in metric_columns_to_summarize if col in kfold_results_df.columns]
        
        # Calculate mean and std dev for existing numeric metrics
        avg_metrics = kfold_results_df[existing_metric_columns_in_results].mean(numeric_only=True)
        std_metrics = kfold_results_df[existing_metric_columns_in_results].std(numeric_only=True)

        # Log average results with standard deviation
        logging.info(f"Avg Best/Last Epoch:          {avg_metrics.get('best_epoch', np.nan):.1f} +/- {std_metrics.get('best_epoch', np.nan):.1f}")
        logging.info(f"Avg Train Loss:               {avg_metrics.get('train_loss', np.nan):.4f} +/- {std_metrics.get('train_loss', np.nan):.4f}")
        logging.info(f"Avg Train F1 (Macro):         {avg_metrics.get('train_f1_macro', np.nan):.4f} +/- {std_metrics.get('train_f1_macro', np.nan):.4f}")
        logging.info(f"Avg Validation Loss:          {avg_metrics.get('valid_loss', np.nan):.4f} +/- {std_metrics.get('valid_loss', np.nan):.4f}")
        logging.info(f"Avg Validation Accuracy:      {avg_metrics.get('valid_acc', np.nan):.4f} +/- {std_metrics.get('valid_acc', np.nan):.4f}")
        logging.info(f"Avg Validation AUC:           {avg_metrics.get('valid_auc', np.nan):.4f} +/- {std_metrics.get('valid_auc', np.nan):.4f}")
        logging.info(f"Avg Validation F1 (Macro):    {avg_metrics.get('valid_f1_macro', np.nan):.4f} +/- {std_metrics.get('valid_f1_macro', np.nan):.4f}")
        logging.info(f"Avg Validation F1 (Dementia): {avg_metrics.get('valid_f1_dementia', np.nan):.4f} +/- {std_metrics.get('valid_f1_dementia', np.nan):.4f}")
        logging.info(f"Avg Val Precision (Dementia): {avg_metrics.get('valid_precision_dementia', np.nan):.4f} +/- {std_metrics.get('valid_precision_dementia', np.nan):.4f}")
        logging.info(f"Avg Val Recall (Dementia):    {avg_metrics.get('valid_recall_dementia', np.nan):.4f} +/- {std_metrics.get('valid_recall_dementia', np.nan):.4f}")
        
        # Save the detailed fold results to CSV
        kfold_results_df.to_csv(TRAINING_LOG_PATH, index=False)
        logging.info(f"K-fold results summary saved to {TRAINING_LOG_PATH}")

        # --- Process and Display OOF Results ---
        if len(overall_oof_true) > 0 and len(overall_oof_pred) > 0 and len(overall_oof_true) == len(overall_oof_pred):
            logging.info("\n--- Overall Out-of-Fold (OOF) Metrics & Confusion Matrix ---")
            # Calculate overall OOF accuracy
            oof_acc = accuracy_score(overall_oof_true, overall_oof_pred)
            logging.info(f"Overall OOF Accuracy: {oof_acc:.4f} (Based on {len(overall_oof_true)} predictions)")
            
            # Calculate and log OOF classification report
            # Determine labels present in OOF results for the report, ensuring they are valid indices for label_encoder
            oof_present_labels_numeric = np.unique(np.concatenate((overall_oof_true, overall_oof_pred))).astype(int)
            # Filter labels to be within the range of what label_encoder knows
            valid_oof_labels_for_report = [lbl for lbl in oof_present_labels_numeric if lbl < len(label_encoder.classes_)]
            oof_target_names_for_report = [label_encoder.classes_[i] for i in valid_oof_labels_for_report]
            
            if not oof_target_names_for_report: # Handle case where no valid labels for report
                 logging.error("Could not map OOF labels to target names for classification report. Skipping OOF report.")
            else:
                 logging.info("Overall OOF Classification Report:\n" +
                              classification_report(overall_oof_true, overall_oof_pred,
                                                    labels=valid_oof_labels_for_report, 
                                                    target_names=oof_target_names_for_report,
                                                    zero_division=0))

            # Calculate and log OOF confusion matrix using all known classes for consistent structure
            cm_oof_labels = np.arange(len(label_encoder.classes_))
            cm_oof = confusion_matrix(overall_oof_true, overall_oof_pred, labels=cm_oof_labels)
            logging.info(f"Overall OOF Confusion Matrix (Rows: True Labels, Cols: Predicted Labels):\n{cm_oof}")

            # Plot and save the OOF confusion matrix
            try:
                disp = ConfusionMatrixDisplay(confusion_matrix=cm_oof, display_labels=label_encoder.classes_)
                fig, ax = plt.subplots(figsize=(8, 6))
                disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='d') # Display counts in cells
                plt.title("Overall Out-of-Fold Confusion Matrix (Best/Last Epoch per Fold)")
                plt.tight_layout()
                plt.savefig(OOF_CM_PATH)
                plt.close(fig) # Close the plot figure to free memory
                logging.info(f"Overall OOF confusion matrix plot saved to {OOF_CM_PATH}")
            except Exception as e:
                logging.error(f"Error plotting/saving OOF confusion matrix: {e}", exc_info=True)
        else:
            logging.warning("Skipping OOF Confusion Matrix and metrics calculation: OOF predictions are missing, empty, or mismatched in length.")

    else:
        logging.error("K-Fold training did not produce a results DataFrame or the DataFrame was empty. Cannot summarize results.")

    # --- Final Timing ---
    main_end_time = time.time()
    logging.info(f"Total execution time: {(main_end_time - main_start_time) / 60:.2f} minutes.")
    logging.info(f"===== Execution finished. Output saved to {OUTPUT_DIR} =====")
