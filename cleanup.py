PROJECT="$HOME/Documents/IOS_FRAMEWORKS/executorch/SpotteNSFTML"

RUN1="$HOME/SpotteRuns/fiftyone-smoke-20261225"

RUN2="$HOME/SpotteRuns/fiftyone-smoke-prep-20261225"

echo "========== ITEMS TO DELETE =========="

for ITEM in "$PROJECT/.venv" "$RUN1" "$RUN2"; do
    if [ -e "$ITEM" ]; then
        du -sh "$ITEM"
        echo "$ITEM"
    else
        echo "Not found: $ITEM"
    fi
done

echo ""
echo "========== CONFIRM CLEANUP =========="
read -r "CONFIRM?Type DELETE to permanently remove these items: "

if [ "$CONFIRM" != "DELETE" ]; then
    echo "Cleanup cancelled."
    exit 0
fi

echo ""
echo "========== REMOVING =========="

if [ -n "${VIRTUAL_ENV:-}" ] && [ "$VIRTUAL_ENV" = "$PROJECT/.venv" ]; then
    deactivate
fi

rm -rf -- "$PROJECT/.venv"
rm -rf -- "$RUN1"
rm -rf -- "$RUN2"

echo ""
echo "========== VERIFY =========="

test ! -e "$PROJECT/.venv" && echo "Project environment removed."
test ! -e "$RUN1" && echo "First smoke-test directory removed."
test ! -e "$RUN2" && echo "Second smoke-test directory removed."

echo ""
echo "Cleanup complete."
