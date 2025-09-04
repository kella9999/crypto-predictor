#!/bin/bash
set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Log directory
LOG_DIR="logs"
mkdir -p "$LOG_DIR"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/training_$TIMESTAMP.log"

# Function for logging
log() {
    echo -e "${GREEN}[$(date '+%Y-%m-%d %H:%M:%S')]${NC} $1" | tee -a "$LOG_FILE"
}

error() {
    echo -e "${RED}[ERROR][$(date '+%Y-%m-%d %H:%M:%S')]${NC} $1" | tee -a "$LOG_FILE"
}

warning() {
    echo -e "${YELLOW}[WARNING][$(date '+%Y-%m-%d %H:%M:%S')]${NC} $1" | tee -a "$LOG_FILE"
}

# Check if required files exist
check_requirements() {
    log "Checking requirements..."
    
    # Check Python
    if ! command -v python3 &> /dev/null; then
        error "Python3 is not installed"
        exit 1
    fi

    # Check data directory
    if [ ! -d "backend/data" ]; then
        warning "Data directory not found. Creating..."
        mkdir -p backend/data
    fi

    log "All requirements satisfied"
}

# Train single coin function
train_coin() {
    local coin=$1
    local tf=$2
    local mode=$3
    
    log "Training $coin $tf ($mode)"
    
    case $mode in
        "normal")
            python train.py --coin "$coin" --timeframe "$tf" >> "$LOG_FILE" 2>&1
            ;;
        "multitask")
            python train_multitask.py "$coin" --rows 3000 --use_phase12 >> "$LOG_FILE" 2>&1
            ;;
        "enhanced")
            python train_enhanced.py "$coin" "$tf" --debug >> "$LOG_FILE" 2>&1
            ;;
    esac

    if [ $? -eq 0 ]; then
        log "Successfully trained $coin $tf"
        return 0
    else
        error "Training failed for $coin $tf"
        return 1
    fi
}

# Main training function
main() {
    log "Starting training process..."
    log "Log file: $LOG_FILE"
    
    check_requirements

    # Coins to train
    COINS=("BTCUSDT" "ETHUSDT" "BNBUSDT" "SOLUSDT" "ADAUSDT" "XRPUSDT")
    TIMEFRAMES=("3m" "5m" "15m")
    
    # Training modes for each timeframe
    declare -A TRAINING_MODES=(
        ["3m"]="multitask"
        ["5m"]="normal"
        ["15m"]="enhanced"
    )

    successful=0
    failed=0

    for coin in "${COINS[@]}"; do
        for tf in "${TIMEFRAMES[@]}"; do
            mode=${TRAINING_MODES[$tf]}
            
            if train_coin "$coin" "$tf" "$mode"; then
                ((successful++))
            else
                ((failed++))
            fi
            
            # Add delay between trainings to avoid rate limiting
            sleep 2
        done
    done

    # Summary
    log "Training completed: $successful successful, $failed failed"
    
    if [ $failed -gt 0 ]; then
        error "Some trainings failed. Check $LOG_FILE for details"
        exit 1
    else
        log "All trainings completed successfully"
    fi
}

# Run main function
main "$@"
